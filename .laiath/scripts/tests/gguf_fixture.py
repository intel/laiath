# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stdlib GGUF v3 writer for synthetic probe fixtures (metadata + tensor names only)."""
from __future__ import annotations

import struct
from pathlib import Path


def _s(x: str) -> bytes:
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


_TYPED = {"i32": (5, "<i"), "f32": (6, "<f"), "u64": (10, "<Q"), "u32": (4, "<I")}


class Typed:
    """Explicit GGUF scalar type; a list value makes a typed array (even one element)."""

    def __init__(self, kind: str, v):
        if kind not in _TYPED:
            raise ValueError(kind)
        self.kind, self.v = kind, v


def _val(v) -> tuple:
    if isinstance(v, Typed):
        t, fmt = _TYPED[v.kind]
        if isinstance(v.v, (list, tuple)):
            return 9, struct.pack("<IQ", t, len(v.v)) + b"".join(struct.pack(fmt, e) for e in v.v)
        return t, struct.pack(fmt, v.v)
    if isinstance(v, bool):
        return 7, struct.pack("<?", v)
    if isinstance(v, int):
        return 4, struct.pack("<I", v)
    if isinstance(v, str):
        return 8, _s(v)
    if isinstance(v, list):
        body = b"".join(_val(e)[1] for e in v)
        et = _val(v[0])[0] if v else 8
        return 9, struct.pack("<IQ", et, len(v)) + body
    raise TypeError(type(v))


def write_gguf(path: Path, meta: dict, tensors: list) -> Path:
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for k, v in meta.items():
        t, b = _val(v)
        out += _s(k) + struct.pack("<I", t) + b
    for i, t in enumerate(tensors):
        if isinstance(t, str):  # name only: one F32 dim of 4
            out += _s(t) + struct.pack("<IQIQ", 1, 4, 0, i * 32)
        else:  # (name, dims, ggml type id)
            name, dims, ty = t
            out += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
            out += struct.pack("<IQ", ty, i * 32)
    out += b"\0" * (-len(out) % 32)
    Path(path).write_bytes(bytes(out))
    return Path(path)


def _toks(extra: list) -> list:
    return [f"t{i}" for i in range(12)] + extra


def nemotron_shaped(path: Path) -> Path:
    meta = {"general.architecture": "nemotron_h_moe",
            "nemotron_h_moe.context_length": 262144,
            "tokenizer.chat_template": "{{ messages }}",
            "tokenizer.ggml.tokens": _toks(["<think>", "</think>", "<tool_call>", "</tool_call>"])}
    return write_gguf(path, meta, ["token_embd.weight", "blk.0.ssm_in.weight", "output.weight"])


def dense_vision_mtp(path: Path) -> Path:
    meta = {"general.architecture": "densevl",
            "densevl.context_length": 131072, "densevl.nextn_predict_layers": 1,
            "tokenizer.chat_template": "{% for t in tools %}<tool_call>{% endfor %}",
            "tokenizer.ggml.tokens": _toks(["<think>", "</think>"])}
    return write_gguf(path, meta, ["token_embd.weight", "blk.0.attn_q.weight",
                                   "v.blk.0.attn_q.weight", "mm.0.weight"])


def minimal_dense(path: Path) -> Path:
    meta = {"general.architecture": "plaindense",
            "plaindense.context_length": 4096,
            "tokenizer.chat_template": "{{ messages }}",
            "tokenizer.ggml.tokens": _toks([])}
    return write_gguf(path, meta, ["token_embd.weight", "blk.0.attn_q.weight"])


def tokenizer_meta(tokens, token_types, bos, eos, pad, eot, add_bos, add_eos, pre, template) -> dict:
    """Tokenizer-shaped metadata; None values are omitted. eos may be an int or a list (u32 array)."""
    meta = {"tokenizer.ggml.tokens": list(tokens),
            "tokenizer.ggml.token_type": Typed("i32", list(token_types))}
    for key, v in (("bos_token_id", bos), ("eos_token_id", eos), ("padding_token_id", pad),
                   ("eot_token_id", eot)):
        if v is not None:
            meta[f"tokenizer.ggml.{key}"] = Typed("u32", list(v)) if isinstance(v, (list, tuple)) else v
    if add_bos is not None:
        meta["tokenizer.ggml.add_bos_token"] = bool(add_bos)
    if add_eos is not None:
        meta["tokenizer.ggml.add_eos_token"] = bool(add_eos)
    if pre is not None:
        meta["tokenizer.ggml.pre"] = pre
    if template is not None:
        meta["tokenizer.chat_template"] = template
    return meta
