# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Cache default for reference repos, the BFCL venv default and the single-literal rule of scope_validate.py."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parents[1]
sys.path.insert(0, str(SCRIPTS))

import laiath_tmp  # noqa: E402
import ref_repos  # noqa: E402


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("LAIATH_REF_REPOS_DIR", "LAIATH_CACHE_DIR")}
    env.update(extra)
    return env


class DefaultCacheTest(unittest.TestCase):
    def setUp(self):
        laiath_tmp._LEGACY_WARNED.clear()

    def test_env_wins(self):
        with mock.patch.dict(os.environ, {"LAIATH_REF_REPOS_DIR": "/somewhere/refs"}):
            self.assertEqual(ref_repos.default_cache(), "/somewhere/refs")

    def test_new_default_is_checkout_cache(self):
        with tempfile.TemporaryDirectory(dir=laiath_tmp.run_root()) as home:
            with mock.patch.dict(os.environ, _clean_env(), clear=True), \
                    mock.patch("os.path.expanduser", return_value=home):
                got = Path(ref_repos.default_cache())
        self.assertEqual(got, ROOT / ".laiath" / "cache" / "refs")
        self.assertIsInstance(ref_repos.default_cache(), str)

    def test_cache_dir_override_and_legacy_fallback(self):
        with tempfile.TemporaryDirectory(dir=laiath_tmp.run_root()) as d:
            home, cache = Path(d, "home"), Path(d, "cache")
            legacy = home / ".cache" / "laiath" / "refs"
            legacy.mkdir(parents=True)
            with mock.patch.dict(os.environ, _clean_env(LAIATH_CACHE_DIR=str(cache)), clear=True), \
                    mock.patch("os.path.expanduser", return_value=str(home)), \
                    mock.patch("sys.stderr") as err:
                first = ref_repos.default_cache()
                second = ref_repos.default_cache()
            self.assertEqual(first, str(legacy))
            self.assertEqual(second, str(legacy))
            notices = [c for c in err.write.call_args_list if "legacy cache" in str(c)]
            self.assertEqual(len(notices), 1)
            self.assertFalse((cache / "refs").exists())
            # once the new dir exists it wins over the legacy one
            (cache / "refs").mkdir(parents=True)
            with mock.patch.dict(os.environ, _clean_env(LAIATH_CACHE_DIR=str(cache)), clear=True), \
                    mock.patch("os.path.expanduser", return_value=str(home)):
                self.assertEqual(ref_repos.default_cache(), str(cache / "refs"))


class ShellAndLiteralTest(unittest.TestCase):
    def test_lib_env_syntax_and_default(self):
        lib = ROOT / "tools" / "server" / "lib_env.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(lib)], capture_output=True).returncode, 0)
        text = lib.read_text(encoding="utf-8")
        self.assertIn("BFCL_VENV:-", text)
        self.assertIn("laiath_tmp.py", text)
        self.assertNotIn(".laiath/tmp/bfcl-venv", text)

    def test_probe_scripts_default_bin(self):
        for name in ("build_and_run.sh", "topology.sh"):
            text = (ROOT / "workloads" / "multicard" / "probes" / name).read_text(encoding="utf-8")
            self.assertIn("${BIN:-", text)
            self.assertIn("laiath_tmp.py", text)

    def test_scope_validate_has_no_own_refs_literal(self):
        text = (SCRIPTS / "scope_validate.py").read_text(encoding="utf-8")
        self.assertNotIn('".cache", "laiath", "refs"', text)
        self.assertNotIn(".cache/laiath/refs", text)
        self.assertIn("ref_repos.default_cache()", text)


if __name__ == "__main__":
    unittest.main()
