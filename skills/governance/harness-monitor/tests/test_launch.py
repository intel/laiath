# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for harness-monitor launch.py (L16)."""
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAUNCH = HERE.parent / "launch.py"
spec = importlib.util.spec_from_file_location("launch", LAUNCH)
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)

FIXTURE = HERE / "fixtures" / "make_fixture.py"


def occupy(port=0):
    s = socket.socket()
    s.bind(("127.0.0.1", port))
    s.listen(1)
    return s


class Ports(unittest.TestCase):
    # main() stops this session's recorded monitors: never let a test touch the real registry
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._orig = launch.registry_dir
        launch.registry_dir = lambda: self.tmp
        # HOOK-CHANGE-TRIAGE 2026-12-13 the child's registry is STATE_ROOT/<session>.json, not TMP: under a Claude session
        # with a live monitor the child reused it and exited 0. A test-only session id isolates it. verdict: TEST-WRONG
        self.env = dict(os.environ, TMP=str(self.tmp), TEMP=str(self.tmp), TMPDIR=str(self.tmp),
                        CLAUDE_CODE_SESSION_ID=f"ports-test-{os.getpid()}-{id(self)}")

    def tearDown(self):
        launch.registry_dir = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_auto_skips_occupied(self):
        s = occupy(0)
        try:
            p = s.getsockname()[1]
            got = launch.pick_port(None, start=p, tries=5)
            self.assertNotEqual(got, p)
            self.assertTrue(p < got < p + 5)
        finally:
            s.close()

    def test_explicit_busy_errors(self):
        s = occupy(0)
        try:
            with self.assertRaises(SystemExit) as c:
                launch.pick_port(s.getsockname()[1])
            self.assertIn("busy", str(c.exception))
        finally:
            s.close()

    def test_explicit_busy_cli_nonzero(self):
        s = occupy(0)
        try:
            r = subprocess.run([sys.executable, str(LAUNCH), "--port", str(s.getsockname()[1])], capture_output=True, text=True, env=self.env)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("busy", r.stderr)
        finally:
            s.close()

    def test_wait_ready_fails_fast_on_exited_child(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        s = occupy(0)  # nobody answers HTTP here
        try:
            t0 = time.time()
            self.assertFalse(launch.wait_ready(f"http://127.0.0.1:{s.getsockname()[1]}/", 10, proc=proc))
            self.assertLess(time.time() - t0, 2)
        finally:
            s.close()

    def test_repo_flag_reaches_child_and_no_current_task(self):
        self.assertFalse(hasattr(launch, "current_task"))
        seen = {}

        class P:
            pid = 1

            def poll(self):
                return None

        def fake(cmd, **kw):
            seen["cmd"] = cmd
            seen["kw"] = kw
            return P()

        orig = launch.subprocess.Popen
        launch.subprocess.Popen = fake
        try:
            with tempfile.TemporaryDirectory() as d:
                launch.main(["--repo", "/some/wt", "--port", "0", "--no-wait", "--state-dir", d])
        finally:
            launch.subprocess.Popen = orig
        cmd = seen["cmd"]
        self.assertEqual(cmd[cmd.index("--repo") + 1], "/some/wt")
        self.assertNotIn("--task", cmd)
        if os.name == "nt":  # hidden own console, never console-less (its console children would open windows)
            flags = seen["kw"].get("creationflags", 0)
            self.assertTrue(flags & 0x08000000 and not flags & 0x00000008, hex(flags))

    def test_monitor_path_is_in_skill(self):
        self.assertEqual(launch.find_monitor(), HERE.parent / "scripts" / "local_monitor.py")
        self.assertTrue(launch.find_monitor().is_file())

    def test_port_zero_reads_listening_port_and_0000_url_uses_loopback(self):
        import contextlib
        import io
        srv_script = self.tmp / "fake_mon.py"
        srv_script.write_text(
            "import argparse, http.server, socketserver\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--repo'); ap.add_argument('--host'); ap.add_argument('--port', type=int)\n"
            "ns, _ = ap.parse_known_args()\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
            "    def log_message(self, *a): pass\n"
            "httpd = socketserver.TCPServer((ns.host, ns.port), H)\n"
            "print(f'listening on {httpd.server_address[1]}', flush=True)\n"
            "httpd.serve_forever()\n",
            encoding="utf-8",
        )
        state = self.tmp / "state"
        state.mkdir()
        (state / "monitor-0.log").write_text("listening on 59999\n", encoding="utf-8")
        orig_mon = launch.MONITOR
        orig_sess = os.environ.get("CLAUDE_CODE_SESSION_ID")
        os.environ["CLAUDE_CODE_SESSION_ID"] = "f22-port-zero-test"
        launch.MONITOR = srv_script
        # HOOK-CHANGE-TRIAGE 2026-12-29 launch.py now exits 6 for a non-loopback host without TLS before spawning; this test
        # covers port 0 and the 0.0.0.0 -> 127.0.0.1 URL mapping with a plain fake child, so bypass that gate. verdict: TEST-WRONG
        orig_lb = launch._is_loopback
        launch._is_loopback = lambda h: True
        pid = None
        try:
            buf, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                rc = launch.main(["--host", "0.0.0.0", "--port", "0", "--state-dir", str(state)])
            out = buf.getvalue()
            m = re.search(r"pid (\d+)", out)
            if m:
                pid = int(m.group(1))
            self.assertEqual(rc, 0, err.getvalue())
            u = re.search(r"^MONITOR_URL (http://127\.0\.0\.1:(\d+)/)$", out, re.M)
            self.assertIsNotNone(u, out)
            real_port = int(u.group(2))
            self.assertGreater(real_port, 0)
            self.assertNotEqual(real_port, 59999)
            recs = launch.read_records()
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["port"], real_port)
            self.assertEqual(recs[0]["host"], "0.0.0.0")
            self.assertEqual(recs[0]["url"], f"http://127.0.0.1:{real_port}/")
        finally:
            launch._is_loopback = orig_lb
            launch.MONITOR = orig_mon
            if pid:
                launch.kill_pid(pid)
                time.sleep(0.2)
            if orig_sess is None:
                os.environ.pop("CLAUDE_CODE_SESSION_ID", None)
            else:
                os.environ["CLAUDE_CODE_SESSION_ID"] = orig_sess

    def test_port_zero_fails_fast_when_child_exits_without_listening_line(self):
        srv_script = self.tmp / "bad_mon.py"
        srv_script.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
        state = self.tmp / "state_bad"
        state.mkdir()
        orig_mon = launch.MONITOR
        orig_sess = os.environ.get("CLAUDE_CODE_SESSION_ID")
        os.environ["CLAUDE_CODE_SESSION_ID"] = "f22-port-zero-fail-test"
        launch.MONITOR = srv_script
        try:
            t0 = time.time()
            with self.assertRaises(SystemExit) as ctx:
                launch.main(["--port", "0", "--state-dir", str(state)])
            self.assertIn("listening port", str(ctx.exception))
            self.assertLess(time.time() - t0, 3.0)
        finally:
            launch.MONITOR = orig_mon
            if orig_sess is None:
                os.environ.pop("CLAUDE_CODE_SESSION_ID", None)
            else:
                os.environ["CLAUDE_CODE_SESSION_ID"] = orig_sess


@unittest.skipUnless(FIXTURE.is_file(), "fixture absent")
class RealLaunch(unittest.TestCase):
    def test_launch_url_answers(self):
        sp = importlib.util.spec_from_file_location("make_fixture", FIXTURE)
        mf = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mf)
        slug = re.sub(r"[^A-Za-z0-9]", "-", str(launch.REPO.resolve()))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mf.build(root / "fx", "debugging", time.time())
            home = root / "home"
            shutil.copytree(root / "fx" / "home" / ".claude" / "projects" / mf.PROJ,
                            home / ".claude" / "projects" / slug)
            (root / "tmp").mkdir()
            env = dict(os.environ, HOME=str(home), USERPROFILE=str(home),
                       TMP=str(root / "tmp"), TEMP=str(root / "tmp"), TMPDIR=str(root / "tmp"))
            r = subprocess.run([sys.executable, str(LAUNCH), "--state-dir", str(root / "state")], capture_output=True, text=True, env=env)
            pid = None
            m = re.search(r"pid (\d+)", r.stdout)
            if m:
                pid = int(m.group(1))
            try:
                self.assertEqual(r.returncode, 0, r.stderr)
                u = re.search(r"^MONITOR_URL (http://127\.0\.0\.1:\d+/)$", r.stdout, re.M)
                self.assertTrue(u, r.stdout)
                self.assertTrue(launch.wait_ready(u.group(1), 5))
            finally:
                if pid:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(pid), "/F", "/T"], capture_output=True)
                    else:
                        os.kill(pid, 9)
                    time.sleep(0.5)


class SessionRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._orig = (launch.registry_dir, os.environ.get("CLAUDE_CODE_SESSION_ID"))
        launch.registry_dir = lambda: self.tmp
        os.environ["CLAUDE_CODE_SESSION_ID"] = "t-sess"
        self.procs = []

    def tearDown(self):
        launch.registry_dir = self._orig[0]
        if self._orig[1] is None:
            os.environ.pop("CLAUDE_CODE_SESSION_ID", None)
        else:
            os.environ["CLAUDE_CODE_SESSION_ID"] = self._orig[1]
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def listener(self):
        code = ("import socket,time,sys;s=socket.socket();s.bind(('127.0.0.1',0));s.listen(1);"
                "print(s.getsockname()[1],flush=True);time.sleep(60)")
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        self.procs.append(p)
        port = int(p.stdout.readline())
        return p, {"pid": p.pid, "port": port, "url": f"http://127.0.0.1:{port}/", "log": "x", "started": "2026-01-01T00:00:00+00:00"}

    def test_round_trip(self):
        p, rec = self.listener()
        launch.write_records([rec])
        self.assertEqual(launch.registry_path(), self.tmp / "t-sess.json")
        self.assertEqual(launch.read_records(), [rec])

    def test_default_session_name(self):
        os.environ.pop("CLAUDE_CODE_SESSION_ID")
        self.assertEqual(launch.registry_path().name, "default.json")

    def test_dead_records_dropped(self):
        p, rec = self.listener()
        dead_pid = {"pid": 99999999, "port": rec["port"], "url": "u", "log": "x", "started": "s"}
        free = socket.socket(); free.bind(("127.0.0.1", 0)); fp = free.getsockname()[1]; free.close()
        dead_port = {"pid": p.pid, "port": fp, "url": "u", "log": "x", "started": "s"}
        launch.write_records([dead_pid, dead_port, rec])
        self.assertEqual(launch.read_records(), [rec])
        self.assertEqual(json.loads(launch.registry_path().read_text()), [rec])

    def test_replace_stops_old_record(self):
        p, rec = self.listener()
        launch.write_records([rec])
        stopped = launch.stop_records()
        self.assertEqual([r["pid"] for r in stopped], [p.pid])
        p.wait(timeout=10)
        self.assertIsNotNone(p.poll())
        new = {"pid": 1, "port": 2, "url": "u", "log": "x", "started": "s"}
        launch.write_records(launch.read_records() + [new])
        self.assertEqual(json.loads(launch.registry_path().read_text()), [new])

    @unittest.skipUnless(os.name == "nt", "port-owner guard is Windows-only")
    def test_reused_pid_not_owning_port_is_not_killed(self):
        a, rec_a = self.listener()
        b, rec_b = self.listener()
        launch.write_records([dict(rec_a, port=rec_b["port"])])  # pid alive, port bound, but by another process
        self.assertEqual(launch.stop_records(), [])
        self.assertIsNone(a.poll())
        self.assertIsNone(b.poll())

    def test_stop_unknown_pid_exits_1_kills_nothing(self):
        p, rec = self.listener()
        launch.write_records([rec])
        self.assertEqual(launch.do_stop(p.pid + 100000), 1)
        self.assertIsNone(p.poll())
        self.assertEqual(launch.read_records(), [rec])

    def test_stop_all_and_list(self):
        self.assertEqual(launch.do_stop(None), 0)
        p, rec = self.listener()
        launch.write_records([rec])
        self.assertEqual(launch.do_list(), 0)
        self.assertEqual(launch.do_stop(None), 0)
        p.wait(timeout=10)
        self.assertEqual(launch.read_records(), [])

    def run_main(self, argv):
        import contextlib
        import io
        buf = io.StringIO()
        started = []

        class P:
            pid = 4242

            def poll(self):
                return None

        orig = launch.subprocess.Popen

        def fake(cmd, **kw):  # only the monitor spawn is faked; tasklist/taskkill still run
            if str(launch.MONITOR) in cmd:
                started.append(cmd)
                return P()
            return orig(cmd, **kw)

        launch.subprocess.Popen = fake
        try:
            with contextlib.redirect_stdout(buf), tempfile.TemporaryDirectory() as d:
                rc = launch.main(argv + ["--no-wait", "--state-dir", d])
        finally:
            launch.subprocess.Popen = orig
        return rc, buf.getvalue(), started

    def test_rerun_reuses_live_monitor(self):
        p, rec = self.listener()
        launch.write_records([rec])
        rc, out, started = self.run_main([])
        self.assertEqual(rc, 0)
        self.assertEqual(started, [])
        self.assertIsNone(p.poll())
        self.assertEqual(out.splitlines()[0], f"MONITOR_URL {rec['url']}")
        self.assertIn("already running (reused)", out)
        self.assertIn("-r, --restart", out)
        self.assertIn("-stop, --stop [PID]", out)
        self.assertNotIn("hint:", out)
        _, out2, _ = self.run_main(["--task", "x", "--port", str(rec["port"] + 1)])
        self.assertIn("only applies with -r", out2)

    def test_restart_stops_then_starts(self):
        p, rec = self.listener()
        launch.write_records([rec])
        rc, out, started = self.run_main(["-r", "--port", "0"])
        self.assertEqual(rc, 0)
        p.wait(timeout=10)
        self.assertEqual(len(started), 1)
        self.assertIn(f"stopped old monitor pid {p.pid}", out)
        self.assertIn("MONITOR_URL", out)
        self.assertIn("-r, --restart", out)

    def test_stop_alias(self):
        p, rec = self.listener()
        launch.write_records([rec])
        rc, out, started = self.run_main(["-stop"])
        self.assertEqual(rc, 0)
        self.assertEqual(started, [])
        p.wait(timeout=10)
        self.assertEqual(launch.read_records(), [])

    def test_dead_record_starts_fresh(self):
        launch.write_records([{"pid": 99999999, "port": 2, "url": "u", "log": "x", "started": "s"}])
        rc, out, started = self.run_main(["--port", "0"])
        self.assertEqual(len(started), 1)
        self.assertNotIn("already running", out)
        self.assertIn("-r, --restart", out)

    def test_host_forwarding_ipv6_url_and_reuse_hint(self):
        rc, out, started = self.run_main(["--host", "::1", "--port", "0"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(started), 1)
        cmd = started[0]
        self.assertEqual(cmd[cmd.index("--host") + 1], "::1")
        self.assertIn("MONITOR_URL http://[::1]:", out)
        p, rec = self.listener()
        launch.write_records([rec])
        _, out2, _ = self.run_main(["--host", "::1"])
        self.assertIn("only applies with -r", out2)
        p.terminate()
        p.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
