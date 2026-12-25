# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""_laiath_tls_check in lib_laiath_server.sh: no blanket curl -k (CT-35/CT-46).

Sources the lib and calls the function; spawns one bash per case (30 s bound).
"""
import os
import shutil
import subprocess
import unittest
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "lib_laiath_server.sh"


@unittest.skipUnless(shutil.which("bash"), "bash not available")
class TlsOptsTests(unittest.TestCase):
    def _check(self, **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_TLS")}
        env.pop("LAIATH_HOST", None)
        env.update(LAIATH_WS="x/laiath", LAIATH_GGUF="models/x.gguf", LAIATH_PORT="18090")
        env.update(extra)
        script = (f'source "{LIB.as_posix()}"; _laiath_tls_check; rc=$?; '
                  'echo "RC=$rc"; echo "SCHEME=$LAIATH_SCHEME"; '
                  'echo "OPTS=$LAIATH_CURL_TLS_OPTS"; echo "PROBE=$LAIATH_PROBE_HOST"; '
                  'echo "NARGS=${#LAIATH_CURL_TLS_ARGS[@]}"; echo "ARG1=${LAIATH_CURL_TLS_ARGS[1]}"')
        r = subprocess.run([shutil.which("bash"), "-c", script], capture_output=True,
                           text=True, env=env, timeout=30)
        out = dict(l.split("=", 1) for l in r.stdout.splitlines() if "=" in l)
        return out, r.stderr

    def test_tls_off_has_no_curl_opts(self):
        out, _ = self._check()
        self.assertEqual((out["RC"], out["SCHEME"], out["OPTS"]), ("0", "http", ""))

    def test_tls_on_verifies_with_cacert_and_cert_name(self):
        out, _ = self._check(LAIATH_TLS_CERT="/c/cert.pem", LAIATH_TLS_KEY="/c/key.pem")
        self.assertEqual(out["SCHEME"], "https")
        self.assertNotIn("-k", out["OPTS"].split())
        self.assertIn("--cacert /c/cert.pem", out["OPTS"])
        self.assertIn("--resolve localhost:18090:127.0.0.1", out["OPTS"])
        self.assertEqual(out["PROBE"], "localhost")

    def test_server_name_used_for_resolve(self):
        out, _ = self._check(LAIATH_TLS_CERT="/c/cert.pem", LAIATH_TLS_KEY="/c/key.pem",
                             LAIATH_TLS_SERVER_NAME="srv.example.com")
        self.assertIn("--resolve srv.example.com:18090:127.0.0.1", out["OPTS"])
        self.assertEqual(out["PROBE"], "srv.example.com")

    def test_insecure_opt_in_loopback_uses_k_with_warning(self):
        out, err = self._check(LAIATH_TLS_CERT="/c/cert.pem", LAIATH_TLS_KEY="/c/key.pem",
                               LAIATH_TLS_INSECURE_LOOPBACK="1")
        self.assertEqual(out["OPTS"], "-k")
        self.assertIn("WARNING", err)

    def test_insecure_opt_in_ignored_for_non_loopback(self):
        out, err = self._check(LAIATH_TLS_CERT="/c/cert.pem", LAIATH_TLS_KEY="/c/key.pem",
                               LAIATH_TLS_INSECURE_LOOPBACK="1", LAIATH_HOST="0.0.0.0")
        self.assertNotIn("-k", out["OPTS"].split())
        self.assertIn("--cacert", out["OPTS"])
        self.assertIn("ignored", err)

    def test_cert_path_with_space_is_one_array_element(self):
        out, _ = self._check(LAIATH_TLS_CERT="/c/a b/cert.pem", LAIATH_TLS_KEY="/c/k.pem")
        self.assertEqual(out["NARGS"], "4")
        self.assertEqual(out["ARG1"], "/c/a b/cert.pem")

    def test_tls_off_array_empty(self):
        out, _ = self._check()
        self.assertEqual(out["NARGS"], "0")

    def test_base_host_defaults_to_probe_host(self):
        text = LIB.read_text(encoding="utf-8")
        self.assertIn('_base_host="${LAIATH_TLS_SERVER_NAME:-$LAIATH_PROBE_HOST}"', text)

    def test_lib_has_no_blanket_k(self):
        lines = LIB.read_text(encoding="utf-8").splitlines()
        self.assertNotIn("verify=False", "\n".join(lines))
        k_lines = [i for i, l in enumerate(lines)
                   if l.strip() in ('LAIATH_CURL_TLS_OPTS="-k"', "LAIATH_CURL_TLS_ARGS=(-k)")]
        self.assertTrue(k_lines)
        for i in k_lines:
            # nearest enclosing `if` above is the loopback-only branch
            ctx = "\n".join(lines[max(0, i - 4):i])
            self.assertIn('LAIATH_TLS_INSECURE_LOOPBACK', "\n".join(lines[max(0, i - 6):i]), ctx)
            self.assertIn('-n "$_loop"', "\n".join(lines[max(0, i - 4):i]))


if __name__ == "__main__":
    unittest.main()
