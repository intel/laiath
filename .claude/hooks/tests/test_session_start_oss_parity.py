# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""session-start.py emits an <oss-parity> block (at most 8 lines) built from laiath_resolve.py and
install_git_hooks.py --check; it is omitted when the resolver is absent and never prints credential values."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

HOOK = Path(HOOKS_DIR) / "session-start.py"
SECRET = "http://proxy-sentinel.invalid:3128"
BLOCK_RE = re.compile(r"<oss-parity>\n.*?</oss-parity>", re.S)


def _run(root, source, extra_env=None):
    env = os.environ.copy()
    for k in ("LAIATH_HEADLESS_GOAL", "CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE"):
        env.pop(k, None)
    env["CLAUDE_PROJECT_DIR"] = str(root)
    env.update(extra_env or {})
    r = subprocess.run([sys.executable, "-I", "-S", str(HOOK)], input=json.dumps({"source": source}),
                       capture_output=True, text=True, env=env, encoding="utf-8", cwd=root, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


def _project(tmp, with_scripts=True, embargo=False):
    root = Path(tmp)
    (root / ".laiath" / "scripts").mkdir(parents=True)
    if with_scripts:
        for name in ("laiath_resolve.py", "install_git_hooks.py"):
            shutil.copy(Path(REPO_ROOT) / ".laiath" / "scripts" / name, root / ".laiath" / "scripts" / name)
    if embargo:
        (root / "embargo").mkdir()
    return root


class OssParityBlock(unittest.TestCase):
    def _block(self, source="startup", **kw):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _run(_project(tmp, **{k: v for k, v in kw.items() if k != "env"}), source, kw.get("env"))
        m = BLOCK_RE.search(ctx)
        return m.group(0) if m else None

    def test_block_present_and_capped_on_startup_and_compact(self):
        for source in ("startup", "compact"):
            with self.subTest(source=source):
                blk = self._block(source)
                self.assertIsNotNone(blk)
                self.assertLessEqual(len(blk.strip().splitlines()), 8)
                self.assertIn("scan_refs.py --staged", blk)

    def test_public_flavour_carries_informational_line(self):
        blk = self._block()
        self.assertIn("flavour: public", blk)
        self.assertIn("internal-only extension tree is absent in this checkout; pointers to it are informational", blk)
        self.assertLessEqual(len(blk.strip().splitlines()), 8)

    def test_full_flavour_has_no_informational_line(self):
        blk = self._block(embargo=True)
        self.assertIn("flavour: full", blk)
        self.assertIn("embargo_present: true", blk)
        self.assertNotIn("informational", blk)

    def test_absent_resolver_omits_section(self):
        self.assertIsNone(self._block(with_scripts=False))

    def test_proxy_value_never_printed(self):
        blk = self._block(env={"HTTPS_PROXY": SECRET, "HF_ENDPOINT": "http://hf-sentinel.invalid"})
        self.assertIn("proxy: set", blk)
        self.assertNotIn("sentinel", blk)
        blk = self._block(env={"HTTPS_PROXY": "", "https_proxy": "", "HF_ENDPOINT": ""})
        self.assertIn("proxy: unset  hf-endpoint: unset", blk)


if __name__ == "__main__":
    unittest.main()
