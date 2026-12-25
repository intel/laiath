# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`gguf_header.py` reads the header of a GGUF file with the standard library only: magic, version, tensor count,
key-value count and the key-value metadata (an array is reported by its length, never expanded)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import gguf_fixture as gf  # noqa: E402

SCRIPT = HERE.parent / "gguf_header.py"

META = {"general.architecture": "plaindense", "plaindense.context_length": 4096,
        "tokenizer.ggml.tokens": ["a", "b", "c"], "general.flag": True}
TENSORS = ["token_embd.weight", "blk.0.attn_q.weight"]


def _known(d) -> Path:
    return gf.write_gguf(Path(d) / "known.gguf", META, TENSORS)


class ReadHeader(unittest.TestCase):
    def setUp(self):
        import gguf_header
        self.gh = gguf_header

    def test_counts_and_version(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.gh.read_header(_known(d))
        self.assertEqual((h["version"], h["tensor_count"], h["kv_count"]), (3, 2, 4))

    def test_metadata_scalars_and_array_length(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.gh.read_header(_known(d))
        m = h["metadata"]
        self.assertEqual(m["general.architecture"], "plaindense")
        self.assertEqual(m["plaindense.context_length"], 4096)
        self.assertIs(m["general.flag"], True)
        self.assertEqual(m["tokenizer.ggml.tokens"], {"array_length": 3})

    def test_arrays_flag_expands_short_arrays_and_truncates_large_ones(self):
        with tempfile.TemporaryDirectory() as d:
            p = _known(d)
            h_full = self.gh.read_header(p, arrays=True, max_array=256)
            self.assertEqual(h_full["metadata"]["tokenizer.ggml.tokens"], ["a", "b", "c"])
            h_trunc = self.gh.read_header(p, arrays=True, max_array=2)
            self.assertEqual(
                h_trunc["metadata"]["tokenizer.ggml.tokens"],
                {"array_length": 3, "truncated": True, "items": ["a", "b"]},
            )
            r = subprocess.run(
                [sys.executable, "-I", str(SCRIPT), "--arrays", "--max-array", "2", str(p)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(
                json.loads(r.stdout)["metadata"]["tokenizer.ggml.tokens"],
                {"array_length": 3, "truncated": True, "items": ["a", "b"]},
            )

    def test_bad_magic_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.gguf"
            p.write_bytes(b"NOPE" + struct.pack("<IQQ", 3, 0, 0))
            with self.assertRaises(ValueError):
                self.gh.read_header(p)

    def test_truncated_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "short.gguf"
            p.write_bytes(b"GGUF" + struct.pack("<I", 3))
            with self.assertRaises(ValueError):
                self.gh.read_header(p)


class Cli(unittest.TestCase):
    def test_prints_json_and_exits_0(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(SCRIPT), str(_known(d))], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["tensor_count"], 2)

    def test_bad_file_exits_1(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.gguf"
            p.write_bytes(b"NOPE" + b"\0" * 20)
            r = subprocess.run([sys.executable, str(SCRIPT), str(p)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("magic", r.stderr)

    def test_help_prints_usage_to_stdout_and_exits_0(self):
        for flag in ("--help", "-h"):
            r = subprocess.run([sys.executable, "-I", str(SCRIPT), flag], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("Usage", r.stdout)
            self.assertEqual(r.stderr, "")

    def test_unknown_flag_exits_2_with_usage(self):
        r = subprocess.run([sys.executable, "-I", str(SCRIPT), "--nope"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("Usage", r.stderr)

    def test_no_argument_exits_2_with_usage(self):
        r = subprocess.run([sys.executable, "-I", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("Usage", r.stderr)

    def test_imports_only_the_standard_library(self):
        text = SCRIPT.read_text(encoding="utf-8")
        for banned in ("import gguf", "import blake3", "import numpy"):
            self.assertNotIn(banned, text)


if __name__ == "__main__":
    unittest.main()
