# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""launch.py: a refused child surfaces its error line; a non-loopback host needs consent (exit 6)."""
import importlib.util
import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("launch_monbind", HERE.parent / "launch.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)

REFUSAL = "error: refusing to bind harness monitor to non-loopback address 0.0.0.0 without TLS; pass --tls-cert and --tls-key"


class MonBind(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=str(launch.REPO / ".laiath" / "tmp") if (launch.REPO / ".laiath" / "tmp").is_dir() else None))
        self.saved = (launch.registry_dir, launch.lan_approved, launch.make_self_signed, launch.spawn_monitor,
                      os.environ.get("LAIATH_MONITOR_LAN_APPROVED"))
        launch.registry_dir = lambda: self.tmp
        os.environ.pop("LAIATH_MONITOR_LAN_APPROVED", None)

    def tearDown(self):
        launch.registry_dir, launch.lan_approved, launch.make_self_signed, launch.spawn_monitor, env = self.saved
        if env is None:
            os.environ.pop("LAIATH_MONITOR_LAN_APPROVED", None)
        else:
            os.environ["LAIATH_MONITOR_LAN_APPROVED"] = env
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = launch.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_refusal_line_surfaces_and_no_retry_loop(self):
        fake = self.tmp / "fake_monitor.py"
        fake.write_text(f"import sys\nprint({REFUSAL!r}, file=sys.stderr)\nsys.exit(2)\n")
        ns = launch.argparse.Namespace(port=None, task=None, state_dir=None, open=False, no_wait=False,
                                       repo=str(launch.REPO), tls_cert=None, tls_key=None)
        with self.assertRaises(SystemExit) as c:
            launch.spawn_monitor(fake, ns, "127.0.0.1", False, self.tmp, None)
        msg = str(c.exception)
        self.assertIn("refusing to bind harness monitor to non-loopback", msg)
        self.assertNotIn("tries", msg)
        self.assertEqual(len(list(self.tmp.glob("monitor-*.log"))), 1)  # one spawn, not 20

    def test_refusal_line_with_explicit_port(self):
        fake = self.tmp / "fake_monitor.py"
        fake.write_text(f"import sys\nprint({REFUSAL!r}, file=sys.stderr)\nsys.exit(2)\n")
        ns = launch.argparse.Namespace(port=launch.pick_port(None, start=29000), task=None, state_dir=None, open=False,
                                       no_wait=False, repo=str(launch.REPO), tls_cert=None, tls_key=None)
        with self.assertRaises(SystemExit) as c:
            launch.spawn_monitor(fake, ns, "127.0.0.1", False, self.tmp, None)
        self.assertIn("refusing to bind", str(c.exception))

    def test_nonloopback_without_tls_exits_6_before_spawn(self):
        launch.spawn_monitor = lambda *a, **k: self.fail("spawned")
        rc, _, err = self.run_main(["--host", "0.0.0.0", "--state-dir", str(self.tmp)])
        self.assertEqual(rc, 6)
        self.assertIn("NONLOOPBACK-NEEDS-CONSENT host=0.0.0.0", err)
        for token in ("SSH tunnel", "--tls-cert", "--tls-self-signed"):
            self.assertIn(token, err)

    def test_self_signed_without_approval_exits_6(self):
        launch.spawn_monitor = lambda *a, **k: self.fail("spawned")
        launch.lan_approved = lambda d: False
        os.environ["LAIATH_MONITOR_LAN_APPROVED"] = "d-x"
        rc, _, err = self.run_main(["--host", "0.0.0.0", "--tls-self-signed", "--state-dir", str(self.tmp)])
        self.assertEqual(rc, 6)
        self.assertIn("LAN-NEEDS-APPROVAL", err)

    def test_self_signed_with_approval_launches_tls(self):
        seen = {}
        launch.lan_approved = lambda d: d == "d-ok"
        launch.make_self_signed = lambda repo, host: ("c.pem", "k.pem")

        class P:
            pid = 4242
            def poll(self):
                return None
            def terminate(self):
                pass

        def fake_spawn(mon, ns, host, tls, state, sid):
            seen.update(tls=tls, cert=ns.tls_cert, key=ns.tls_key)
            return P(), 18999, state / "monitor-18999.log"
        launch.spawn_monitor = fake_spawn
        os.environ["LAIATH_MONITOR_LAN_APPROVED"] = "d-ok"
        rc, out, _ = self.run_main(["--host", "0.0.0.0", "--tls-self-signed", "--no-wait", "--state-dir", str(self.tmp)])
        self.assertEqual(rc, 0)
        self.assertEqual(seen, {"tls": True, "cert": "c.pem", "key": "k.pem"})
        self.assertIn("https://127.0.0.1:18999/", out)

    def test_loopback_unaffected(self):
        self.assertTrue(launch._is_loopback("127.0.0.1"))
        self.assertTrue(launch._is_loopback("[::1]"))
        self.assertFalse(launch._is_loopback("0.0.0.0"))
        self.assertFalse(launch._is_loopback("198.51.100.5"))
        self.assertFalse(launch._is_loopback("127.example.com"))

    def test_self_signed_key_is_private_and_short_lived(self):
        cert, key = launch.make_self_signed(self.tmp, "0.0.0.0")
        if os.name != "nt":
            self.assertEqual(os.stat(key).st_mode & 0o777, 0o600)
        self.assertTrue(Path(cert).is_file())
        self.assertIn(".laiath", str(key))


if __name__ == "__main__":
    unittest.main()
