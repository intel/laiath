#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Write the model manifest the model-enable drivers read: stop ids, control markers, thinking default,
layer kinds, context limit, server args, refseq path and the dominant routed-expert quant type.

Usage: me_manifest.py --gguf <p> --out <json> [--hf-config <generation_config.json>] [--max-ctx N] [--server-args "<args>"]
Header only: the tensor data of the GGUF is read once, for its sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / ".laiath" / "scripts"))
import capability_probe as cp  # noqa: E402
import gguf_header as gh  # noqa: E402

CONTROL = 3  # tokenizer.ggml.token_type of a control token
THINK_SETS = (("<think>", "</think>"), ("<|content_thinking|>",))  # the second: Inkling (block ends with <|end_message|>)
TURN_END = re.compile(r"end|eos|eot", re.I)
NOT_STOP = re.compile(r"end_message")  # ends every message block (also the thinking block), not the turn
EFFORT_DEFAULT = re.compile(r"reasoning_effort is not none else ([0-9.]+)")
# Muse-Glimmer style: reasoning_effort defaults to a level and the reasoning is a `to=self` message-header turn (no think markers)
EFFORT_HEADER = re.compile(r"reasoning_effort\s*\|\s*default\('([a-z0-9.]+)'")
KEEP_ARRAYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type")


def read_gguf(path):
    """(metadata with the token arrays kept, [(tensor name, dims, ggml type id)]); header only."""
    with open(path, "rb") as fh:
        r = gh._Reader(fh)
        if r.take(4) != gh.MAGIC:
            raise ValueError("bad magic: not a GGUF file")
        r.unpack("<I")
        n_tensors, n_kv = r.unpack("<Q"), r.unpack("<Q")
        meta = {}
        for _ in range(n_kv):
            key, vtype = r.string(), r.unpack("<I")
            if vtype == gh._ARRAY and key in KEEP_ARRAYS:
                etype, n = r.unpack("<I"), r.unpack("<Q")
                meta[key] = [gh._value(r, etype) for _ in range(n)]
            else:
                meta[key] = gh._value(r, vtype)
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.unpack("<Q") for _ in range(r.unpack("<I"))]
            ty = r.unpack("<I")
            r.unpack("<Q")
            infos.append((name, dims, ty))
    return meta, infos


def quant_key(infos):
    """Lower-case ggml type name holding the most routed-expert bytes."""
    by_type = {}
    for name, dims, ty in infos:
        if "_exps." in name and name.endswith(".weight"):
            elems, nbytes = cp._TYPE_SIZE[ty]
            n = 1
            for d in dims:
                n *= d
            by_type[ty] = by_type.get(ty, 0) + n // elems * nbytes
    if not by_type:  # dense GGUF: the type with most bytes over blk.* weight matrices
        for name, dims, ty in infos:
            if name.startswith("blk.") and name.endswith(".weight") and len(dims) >= 2:
                elems, nbytes = cp._TYPE_SIZE[ty]
                n = 1
                for d in dims:
                    n *= d
                by_type[ty] = by_type.get(ty, 0) + n // elems * nbytes
    if not by_type:
        raise ValueError("quant_key: no blk weight tensors")
    return cp._GGML_TYPES[max(by_type, key=by_type.get)].lower()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build(meta, *, model, gguf_sha256, layer_kinds, quant, hf_eos=(), max_ctx, server_args, refseq):
    """The manifest dict from GGUF metadata (token arrays included)."""
    tokens, types = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
    template = meta.get("tokenizer.chat_template", "")
    control = {i: t for i, (t, ty) in enumerate(zip(tokens, types)) if ty == CONTROL}
    think = next((list(ms) for ms in THINK_SETS if all(m in tokens and m in template for m in ms)), [])
    stop = {meta["tokenizer.ggml.eos_token_id"], *hf_eos}
    stop |= {i for i, t in control.items() if t in template and TURN_END.search(t) and not NOT_STOP.search(t)}
    default = re.search(r"enable_thinking if enable_thinking is defined else (True|False)", template)
    effort = EFFORT_DEFAULT.search(template)
    thinking_default = bool(think) and ((bool(default) and default.group(1) == "True") or
                                        (effort is not None and float(effort.group(1)) > 0))
    hdr = EFFORT_HEADER.search(template)
    if hdr and "to=self" in template and hdr.group(1) not in ("none", "off", "0"):
        thinking_default = True
    return {
        "model": model,
        "gguf_sha256": gguf_sha256,
        "bos_id": meta.get("tokenizer.ggml.bos_token_id"),
        "stop_ids": sorted(stop),
        "control_markers": [t for t in control.values() if t not in think],
        "think_markers": think,
        "thinking_default": thinking_default,
        "layer_kinds": layer_kinds,
        "max_ctx": max_ctx,
        "server_args": server_args,
        "refseq": refseq,
        "quant_key": quant,
    }


def hf_eos_ids(path):
    eos = json.loads(Path(path).read_text(encoding="utf-8"))["eos_token_id"]
    return eos if isinstance(eos, list) else [eos]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf-config", help="HF generation_config.json whose eos_token_id list joins stop_ids")
    ap.add_argument("--max-ctx", type=int, help="context limit (default: the GGUF context_length)")
    ap.add_argument("--server-args", default="", help="server arguments, one shell-quoted string")
    a = ap.parse_args(argv)
    try:
        meta, infos = read_gguf(a.gguf)
    except (OSError, ValueError, struct.error) as e:
        print(f"me_manifest: {a.gguf}: {e}", file=sys.stderr)
        return 1
    out = Path(a.out)
    arch = meta["general.architecture"]
    m = build(meta, model=out.stem, gguf_sha256=sha256_file(a.gguf),
              layer_kinds=cp.facts(meta, infos)["layer_kinds"], quant=quant_key(infos),
              hf_eos=hf_eos_ids(a.hf_config) if a.hf_config else (),
              max_ctx=a.max_ctx or meta[f"{arch}.context_length"], server_args=shlex.split(a.server_args),
              refseq=f"workloads/modelenable/refseq/{out.stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ME_MANIFEST {out} stop_ids={m['stop_ids']} markers={len(m['control_markers'])} quant_key={m['quant_key']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
