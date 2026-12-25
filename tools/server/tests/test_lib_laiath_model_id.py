# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""_laiath_served_model_id in lib_laiath_server.sh.

Regression: the reasoning/WWB/LLM_BENCH runners run without a venv. On a Linux host
with no venv there may be no `python`, only `python3`, so the old `curl ... | python -c ...` printed nothing
(stderr was hidden) and LAIATH_MODEL came out empty. Each test spawns one bash (30 s bound).
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "lib_laiath_server.sh"
MODELS = json.dumps({"data": [{"id": "qwen-test-model"}, {"id": "second"}]})


def _bash() -> str | None:
    return shutil.which("bash")


def _write_exe(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@unittest.skipUnless(_bash(), "bash not available")
class ServedModelIdTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        # fake curl: prints the /v1/models body, ignores its arguments
        # (printf is a shell builtin: the restricted PATH of the test has no `cat`)
        _write_exe(self.bin / "curl", "#!/bin/sh\nprintf '%s' '" + MODELS + "'\n")
        # the real interpreter, reachable under chosen names only
        self.real_py = sys.executable.replace("\\", "/")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, names, bench_py=None):
        """Run the helper with PATH = fake bin dir holding only `names` as python launchers."""
        for n in names:
            _write_exe(self.bin / n, f'#!/bin/sh\nexec "{self.real_py}" "$@"\n')
        env = {k: v for k, v in os.environ.items() if k.upper() != "BENCH_PY"}
        sysbin = os.path.dirname(_bash()).replace("\\", "/")
        env["PATH"] = f"{self.bin.as_posix()}:{sysbin}"
        if bench_py:
            env["BENCH_PY"] = bench_py
        env["LAIATH_PORT"] = "18090"
        env["LAIATH_WS"] = "x/laiath"       # the library refuses to load without it
        env["LAIATH_GGUF"] = "models/x.gguf"
        r = subprocess.run([_bash(), "-c", f'source "{LIB.as_posix()}"; _laiath_served_model_id'],
                           capture_output=True, text=True, env=env, timeout=30)
        return r

    def test_only_python3_on_path(self):
        """A host where python3 exists, python does not."""
        r = self._run(["python3"])
        self.assertEqual(r.stdout.strip(), "qwen-test-model", r.stderr)

    def test_python_on_path(self):
        """The BFCL/MARVIS venv case still works."""
        r = self._run(["python"])
        self.assertEqual(r.stdout.strip(), "qwen-test-model", r.stderr)

    def test_bench_py_wins_even_with_no_python_on_path(self):
        r = self._run([], bench_py=self.real_py)
        self.assertEqual(r.stdout.strip(), "qwen-test-model", r.stderr)

    def test_no_interpreter_prints_nothing_and_fails(self):
        r = self._run([])
        self.assertEqual(r.stdout.strip(), "")
        self.assertNotEqual(r.returncode, 0)

    def test_laiath_start_fails_loudly_when_model_id_is_empty(self):
        """laiath_start must stop with an error naming the interpreter, not carry on with an
        empty LAIATH_MODEL (which only surfaced later as 'LAIATH_BASE_URL / LAIATH_MODEL not set')."""
        text = LIB.read_text(encoding="utf-8")
        self.assertIn('[ -z "$LAIATH_MODEL" ]', text)
        self.assertIn("could not read the served model id", text)
        self.assertNotIn('| python -c "import sys,json', text)   # the old bare-python pipeline


if __name__ == "__main__":
    unittest.main()
