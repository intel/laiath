# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""TLS options of the e2e clients (CT-35/CT-46). No server needed."""
import os
import ssl
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import anthropic_client  # noqa: E402
import conftest as cf  # noqa: E402
import openai_client  # noqa: E402

MODS = [openai_client, anthropic_client]

pytestmark = [
    pytest.mark.wl('ALL'),
    pytest.mark.suite(['CI', 'Pre-Checkin']),
    pytest.mark.tier('unit'),
    pytest.mark.status('active'),
    pytest.mark.needs_gpu('no'),
    pytest.mark.model('model-agnostic'),
]


@pytest.mark.parametrize("mod", MODS)
def test_non_loopback_http_refused(mod):
    with pytest.raises(ValueError, match="https://"):
        mod.check_base_url("http://10.1.2.3:8080/v1")
    with pytest.raises(ValueError):
        mod.ssl_context_for("http://example.com/v1")


@pytest.mark.parametrize("mod", MODS)
@pytest.mark.parametrize("url", ["http://127.0.0.1:8080/v1", "http://localhost:1/v1", "http://[::1]:8080/v1"])
def test_loopback_http_accepted(mod, url):
    mod.check_base_url(url)
    assert mod.ssl_context_for(url) is None


@pytest.mark.parametrize("mod", MODS)
def test_https_missing_ca_path_raises(mod, tmp_path):
    with pytest.raises(FileNotFoundError):
        mod.ssl_context_for("https://h:1/v1", str(tmp_path / "nope.pem"))


@pytest.mark.parametrize("mod", MODS)
def test_https_bad_ca_file_raises(mod, tmp_path):
    bad = tmp_path / "bad.pem"
    bad.write_text("not a certificate")
    with pytest.raises(ssl.SSLError):
        mod.ssl_context_for("https://h:1/v1", str(bad))


@pytest.mark.parametrize("mod", MODS)
def test_https_passes_ca_path_and_keeps_verification(mod, monkeypatch, tmp_path):
    ca = tmp_path / "ca.pem"
    ca.write_text("x")
    seen = {}
    real = ssl.create_default_context()
    monkeypatch.setattr(real, "load_verify_locations", lambda cafile=None, **k: seen.update(cafile=cafile))
    monkeypatch.setattr(ssl, "create_default_context", lambda *a, **k: real)
    ctx = mod.ssl_context_for("https://h:1/v1", str(ca))
    assert seen["cafile"] == str(ca)
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname


@pytest.mark.parametrize("mod", MODS)
def test_https_ca_from_env(mod, monkeypatch, tmp_path):
    monkeypatch.setenv("LAIATH_CA_BUNDLE", str(tmp_path / "missing.pem"))
    with pytest.raises(FileNotFoundError):
        mod.ssl_context_for("https://h:1/v1")


def test_conftest_refuses_non_loopback_http():
    with pytest.raises(pytest.UsageError, match="--ca-bundle"):
        cf.check_base_url("http://203.0.113.5:8080/v1")
    cf.check_base_url("http://127.0.0.1:8080/v1")
    cf.check_base_url("https://h:8080/v1")


def test_conftest_context_verifies_and_rejects_missing_ca(tmp_path):
    assert cf.ssl_context_for("http://127.0.0.1:1/v1") is None
    ctx = cf.ssl_context_for("https://h:1/v1")
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
    with pytest.raises(pytest.UsageError):
        cf.ssl_context_for("https://h:1/v1", str(tmp_path / "nope.pem"))


def _localhost_pair(d):
    """Self-signed EC cert (CN=localhost, SAN 127.0.0.1 and localhost) and key written under `d`; nothing secret is committed."""
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"),
                                                        x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
            .sign(key, hashes.SHA256()))
    cert_path, key_path = os.path.join(str(d), "test-cert.pem"), os.path.join(str(d), "test-key.pem")
    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(key_path, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    return cert_path, key_path


@pytest.mark.parametrize("mod", MODS)
def test_https_open_url_bypasses_env_proxy(mod, monkeypatch, tmp_path):
    """HTTPS_PROXY points at a closed port; the request must not use it."""
    import http.server
    import threading

    cert, key = _localhost_pair(tmp_path)

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    sctx.load_cert_chain(cert, key)
    srv.socket = sctx.wrap_socket(srv.socket, server_side=True)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv("no_proxy", "")
        monkeypatch.setenv("LAIATH_CA_BUNDLE", cert)
        url = f"https://localhost:{srv.server_address[1]}/ready"
        ctx = mod.ssl_context_for(url)
        with mod.open_url(url, 5.0, ctx) as r:
            assert r.status == 200
    finally:
        srv.shutdown()
        srv.server_close()
