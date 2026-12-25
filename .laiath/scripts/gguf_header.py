#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Read the header of a GGUF file with the standard library only.

Prints one JSON object: version, tensor_count, kv_count and the key-value metadata. A scalar is reported by its
value, a string by its text and an array by its length (`{"array_length": N}`), so a tokenizer table is never
expanded unless `--arrays` is requested (bounded by `--max-array`, default 256; `0` = unlimited).
Needs neither the `gguf` nor the `blake3` package.

Usage: python3 .laiath/scripts/gguf_header.py [--arrays] [--max-array N] <file.gguf>
       exit 0 ok, 1 not a readable GGUF file, 2 bad arguments
       python3 .laiath/scripts/gguf_header.py -h | --help     print this text, exit 0
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

MAGIC = b"GGUF"
# value type id -> struct format of a fixed-size scalar
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9


class _Reader:
    def __init__(self, fh):
        self.fh = fh

    def take(self, n: int) -> bytes:
        b = self.fh.read(n)
        if len(b) != n:
            raise ValueError("file ends inside the header")
        return b

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")


def _value(r: _Reader, vtype: int, arrays: bool = False, max_array: int = 256):
    """Read one value of `vtype`; an array is walked and reported by its length unless `arrays` is set."""
    if vtype in _SCALARS:
        return r.unpack(_SCALARS[vtype])
    if vtype == _STRING:
        return r.string()
    if vtype == _ARRAY:
        etype, n = r.unpack("<I"), r.unpack("<Q")
        if not arrays:
            for _ in range(n):
                _value(r, etype, False, max_array)
            return {"array_length": n}
        if max_array == 0 or n <= max_array:
            return [_value(r, etype, True, max_array) for _ in range(n)]
        items = []
        for idx in range(n):
            val = _value(r, etype, True, max_array)
            if idx < max_array:
                items.append(val)
        return {"array_length": n, "truncated": True, "items": items}
    raise ValueError(f"unknown value type {vtype}")


def read_header(path, arrays: bool = False, max_array: int = 256) -> dict:
    if max_array < 0:
        raise ValueError("max_array must be >= 0")
    with open(path, "rb") as fh:
        r = _Reader(fh)
        if r.take(4) != MAGIC:
            raise ValueError("bad magic: not a GGUF file")
        version = r.unpack("<I")
        tensor_count, kv_count = r.unpack("<Q"), r.unpack("<Q")
        meta = {}
        for _ in range(kv_count):
            key = r.string()
            meta[key] = _value(r, r.unpack("<I"), arrays=arrays, max_array=max_array)
    return {"version": version, "tensor_count": tensor_count, "kv_count": kv_count, "metadata": meta}


def main(argv: list[str]) -> int:
    if argv in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    arrays = False
    max_array = 256
    pos: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--arrays":
            arrays = True
            i += 1
        elif arg == "--max-array":
            if i + 1 >= len(argv):
                print(__doc__, file=sys.stderr)
                return 2
            try:
                max_array = int(argv[i + 1])
            except ValueError:
                print(__doc__, file=sys.stderr)
                return 2
            if max_array < 0:
                print(__doc__, file=sys.stderr)
                return 2
            i += 2
        elif arg.startswith("--max-array="):
            try:
                max_array = int(arg.split("=", 1)[1])
            except ValueError:
                print(__doc__, file=sys.stderr)
                return 2
            if max_array < 0:
                print(__doc__, file=sys.stderr)
                return 2
            i += 1
        elif arg.startswith("-"):
            print(__doc__, file=sys.stderr)
            return 2
        else:
            pos.append(arg)
            i += 1
    if len(pos) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        print(json.dumps(read_header(Path(pos[0]), arrays=arrays, max_array=max_array), indent=2))
    except (OSError, ValueError, struct.error) as exc:
        print(f"gguf_header: {pos[0]}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
