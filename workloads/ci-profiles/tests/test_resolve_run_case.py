# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests of resolve_run_case.py over the real catalog and profiles."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "resolve_run_case.py"
sys.path.insert(0, str(HERE.parent))
import resolve_run_case as rrc  # noqa: E402


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                          text=True, timeout=30)


class ResolveRunCase(unittest.TestCase):
    def test_exact_id_gives_node_profile_and_commands(self):
        cid = "e2e/test_perf_sweep.py::test_perf_sweep_bf16[1k]"
        r = run(cid, "--json", "--model-dir", "M")
        self.assertEqual(r.returncode, 0, r.stderr)
        o = json.loads(r.stdout)
        self.assertEqual(o["rows"], [cid])
        self.assertEqual(o["nodes"], ["workloads/tests_e2e/test_perf_sweep.py::test_perf_sweep_bf16[1k]"])
        self.assertEqual(o["profile"], "Q4_K_M-RADIX-MTP-PERF")
        self.assertIn("--gguf", o["commands"][0])
        self.assertIn("grep -q -- --enable-admin && echo --enable-admin", o["commands"][0])
        self.assertIn("python -m pytest", o["commands"][-2])

    def test_profile_name_selects_all_its_rows(self):
        o = rrc.build("Q4_K_M-RADIX-MTP-PERF", "M", "", 18090, ".", "j.xml")
        self.assertGreater(len(o["rows"]), 1)
        self.assertEqual(len(o["rows"]), len(o["nodes"]))

    def test_server_args_come_from_profile(self):
        o = rrc.build("Q4_K_M-MTP", "M", "", 18090, ".", "j.xml")
        self.assertIn("--max-ctx 4096", o["server"]["server_args"])
        self.assertTrue(o["server"]["gguf"].endswith("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"))

    def test_unit_row_gives_cargo_and_no_server(self):
        o = rrc.build("rust/laiath-core", "M", "", 18090, ".", "j.xml")
        self.assertNotIn("server", o)
        self.assertEqual(o["commands"], ["cd laiath && cargo test -p laiath-core"])

    def test_row_without_profile_needs_pairing(self):
        cid = "e2e/test_chat_template_minijinja.py::test_gemma4_thinking_capability_gate"
        o = rrc.build(cid, "M", "", 18090, ".", "j.xml")
        self.assertEqual(o["profile"], "")
        self.assertNotIn("server", o)
        p = rrc.build(cid, "M", "Q4_K_M-MTP", 18090, ".", "j.xml")
        self.assertIn("server", p)

    def test_unknown_target_exits_1(self):
        r = run("no-such-case")
        self.assertEqual(r.returncode, 1)
        self.assertIn("ERROR", r.stderr)


if __name__ == "__main__":
    unittest.main()
