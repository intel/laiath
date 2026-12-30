# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""laiath_probe_once / laiath_smoke in lib_laiath_server.sh against a stub server.

The stub is a python script that serves /ready, /v1/models, /v1/chat/completions and
/shutdown. It is used both as a plain HTTP server (probe tests) and as a fake
`target/release/laiath-api` binary (smoke tests). Every test spawns one bash with a
30-60 s subprocess timeout; the stub exits on /shutdown or is killed in teardown.
"""
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "lib_laiath_server.sh"
CLI = HERE.parent / "laiath_server.sh"

STUB = """#!%(py)s
import json, os, sys, argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
if "--help" in sys.argv:
    print("  --enable-admin"); sys.exit(0)
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int); ap.add_argument("--host", default="127.0.0.1")
a, _ = ap.parse_known_args()
mode = os.environ.get("STUB_MODE", "ok")
count = os.environ.get("STUB_COUNT_FILE")
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def _send(self, code, obj):
        b = json.dumps(obj, separators=(",", ":")).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/ready": self._send(200, {"ready": True})
        elif self.path == "/v1/models": self._send(200, {"data": [] if mode == "empty" else [{"id": "stub-model"}]})
        else: self._send(404, {})
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0); body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/shutdown":
            self._send(200, {"ok": True}); os._exit(0)
        if self.path == "/v1/chat/completions":
            if count:
                with open(count, "a") as f: f.write(body.get("model", "") + "\\n")
            if mode == "notfound" or body.get("model") != "stub-model":
                self._send(404, {"error": {"code": "model_not_found"}})
            else:
                self._send(200, {"choices": [{"message": {"content": "hi"}}]})
        else: self._send(404, {})
HTTPServer((a.host, a.port or 0), H).serve_forever()
""" % {"py": sys.executable}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(shutil.which("bash") and shutil.which("curl") and os.name == "posix", "needs bash and curl on posix")
class ProbeSmokeTest(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[3] / ".laiath" / "tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="probe-", dir=base))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.ws = self.tmp / "ws"
        rel = self.ws / "target" / "release"
        rel.mkdir(parents=True)
        self.stub = rel / "laiath-api"
        self.stub.write_text(STUB, encoding="utf-8", newline="\n")
        self.stub.chmod(self.stub.stat().st_mode | stat.S_IEXEC)
        self.gguf = self.tmp / "m.gguf"
        self.gguf.write_bytes(b"x")
        self.count = self.tmp / "count.txt"
        self.port = _free_port()
        self.procs: list[subprocess.Popen] = []
        self.addCleanup(self._kill)

    def _kill(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=10)

    def _env(self, mode="ok"):
        env = dict(os.environ)
        env.update(LAIATH_WS=str(self.ws), LAIATH_PORT=str(self.port), LAIATH_GGUF=str(self.gguf),
                   LAIATH_SMOKE_DIR=str(self.tmp / "smoke"), LAIATH_READY_TIMEOUT="30",
                   STUB_MODE=mode, STUB_COUNT_FILE=str(self.count), BENCH_PY=sys.executable)
        return env

    def _start_stub(self, mode):
        p = subprocess.Popen([str(self.stub), "--port", str(self.port)], env=self._env(mode),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(p)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return
            except OSError:
                import time
                time.sleep(0.1)
        self.fail("stub did not listen")

    def _bash(self, script, mode="ok", timeout=60):
        return subprocess.run(["bash", "-c", script], env=self._env(mode), capture_output=True,
                              text=True, timeout=timeout)

    def _requests(self):
        return self.count.read_text().split() if self.count.exists() else []

    def test_probe_uses_served_id(self):
        self._start_stub("ok")
        r = self._bash(f'. "{LIB}"; laiath_probe_once')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("PROBE-OK model=stub-model", r.stdout)
        self.assertEqual(self._requests(), ["stub-model"])  # never `default`

    def test_probe_empty_models_exit_3_and_no_chat_request(self):
        self._start_stub("empty")
        r = self._bash(f'. "{LIB}"; laiath_probe_once')
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertEqual(self._requests(), [])

    def test_probe_first_non_200_exit_4_one_request(self):
        self._start_stub("notfound")
        r = self._bash(f'. "{LIB}"; laiath_probe_once')
        self.assertEqual(r.returncode, 4, r.stderr)
        self.assertIn("status=404", r.stderr)
        self.assertIn("model_not_found", r.stderr)
        self.assertEqual(len(self._requests()), 1)

    def test_smoke_writes_marker_and_stops(self):
        r = self._bash(f'"{CLI}" smoke "{self.gguf}"')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SMOKE-OK model=stub-model", r.stdout)
        markers = list((self.tmp / "smoke").glob("*.ok"))
        self.assertEqual(len(markers), 1)
        self.assertTrue(markers[0].read_text().startswith("SMOKE-OK model=stub-model ts="))
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", self.port), timeout=1).close()

    def test_smoke_404_aborts_without_marker(self):
        r = self._bash(f'"{CLI}" smoke "{self.gguf}"', mode="notfound")
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertFalse((self.tmp / "smoke").exists() and list((self.tmp / "smoke").glob("*.ok")))
        self.assertEqual(len(self._requests()), 1)
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", self.port), timeout=1).close()

    def test_smoke_refuses_when_server_already_listens(self):
        self._start_stub("ok")
        r = self._bash(f'"{CLI}" smoke "{self.gguf}"')
        self.assertEqual(r.returncode, 5, r.stdout + r.stderr)
        self.assertIn("already running", r.stderr)

    def test_stop_matches_process_name_only(self):
        # pgrep/pkill shims record argv; the stop path must use -x (name) and never -f (command line).
        shim = self.tmp / "shim"
        shim.mkdir()
        log = self.tmp / "argv.log"
        for name, rc in (("pgrep", 0), ("pkill", 0)):
            f = shim / name
            f.write_text(f'#!/bin/sh\necho "{name} $*" >> "{log}"\nexit {rc}\n', encoding="utf-8", newline="\n")
            f.chmod(f.stat().st_mode | stat.S_IEXEC)
        # a fake sleep makes the 30 s wait loop instant so the force-kill branch runs too
        f = shim / "sleep"
        f.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8", newline="\n")
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
        env = self._env()
        env["PATH"] = f"{shim}:{env['PATH']}"
        r = subprocess.run(["bash", "-c", f'source "{LIB}"; laiath_stop'], env=env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        lines = log.read_text().splitlines()
        self.assertTrue(any(l.startswith("pgrep") for l in lines), lines)
        self.assertTrue(any(l.startswith("pkill") for l in lines), lines)
        for l in lines:
            self.assertIn(" -x ", l + " ", l)
            self.assertNotIn(" -f ", l + " ", l)

    def test_cli_help_lists_subcommands(self):
        r = subprocess.run(["bash", str(CLI), "--help"], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0)
        for word in ("start", "probe", "smoke", "stop"):
            self.assertIn(word, r.stdout)


if __name__ == "__main__":
    unittest.main()
