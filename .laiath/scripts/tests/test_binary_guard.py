# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""binary_guard: executables outside embargo/ are violations."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import binary_guard  # noqa: E402

PE = b"MZ" + b"\0" * 0x3A + (0x40).to_bytes(4, "little") + b"PE\0\0"


class BinaryGuardTests(unittest.TestCase):
    def _tree(self, td, files):
        for rel, data in files.items():
            p = Path(td, rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)

    def test_magics_flagged(self):
        files = {"a/pe.dat": PE, "a/elf.dat": b"\x7fELF\0\0", "a/m1.dat": b"\xcf\xfa\xed\xfe\0",
                 "a/m2.dat": b"\xca\xfe\xba\xbe\0", "a/m3.dat": b"\xfe\xed\xfa\xce\0"}
        with tempfile.TemporaryDirectory() as td:
            self._tree(td, files)
            self.assertEqual(binary_guard.find_violations(Path(td), list(files)), list(files))

    def test_embargo_exempt_and_text_ok(self):
        files = {"embargo/bin/t.exe": PE, "a/notes.txt": b"a word: MZ", "a/data.npy": b"\x93NUMPY"}
        with tempfile.TemporaryDirectory() as td:
            self._tree(td, files)
            self.assertEqual(binary_guard.find_violations(Path(td), list(files)), [])

    def test_suffix_text_file_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            self._tree(td, {"a/x.DLL": b"plain text"})
            self.assertEqual(binary_guard.find_violations(Path(td), ["a/x.DLL"]), ["a/x.DLL"])

    def test_missing_and_dir_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "d.exe").mkdir()
            self.assertEqual(binary_guard.find_violations(Path(td), ["gone.exe", "d.exe"]), [])

    def test_main_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            self._tree(td, {"a/ok.txt": b"hi"})
            self.assertEqual(binary_guard.main(["--tree", td]), 0)
            self._tree(td, {"a/bad.bin": PE})
            self.assertEqual(binary_guard.main(["--tree", td]), 1)


if __name__ == "__main__":
    unittest.main()
