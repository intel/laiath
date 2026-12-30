# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""F9: harness-monitor server TLS (refuse non-loopback without TLS, HTTPS handshake, bad handshake logged, launch URL scheme)."""
import importlib.util
import socket
import ssl
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
import server  # noqa: E402

spec = importlib.util.spec_from_file_location('launch_tls', HERE.parent / 'launch.py')
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


def _localhost_pair(cert_path, key_path):
    """Self-signed EC cert (CN=localhost, SAN 127.0.0.1) and its key, generated per test session; nothing secret is committed."""
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'localhost')])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]), False)
            .sign(key, hashes.SHA256()))
    Path(cert_path).write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    Path(key_path).write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                 serialization.NoEncryption()))


@pytest.fixture(scope='session')
def tls_pair(tmp_path_factory):
    d = tmp_path_factory.mktemp('tls')
    cert, key = d / 'test-cert.pem', d / 'test-key.pem'
    _localhost_pair(cert, key)
    return str(cert), str(key)


def _argv(tmp_path, *extra):
    return ['--out', str(tmp_path / 'out'), '--home', str(tmp_path / 'home'), '--laiath', str(tmp_path / 'laiath'),
            '--port', '0', '--max-hours', '0.001', *extra]


def _start(tmp_path, *extra):
    urls = []
    th = threading.Thread(target=server.main, args=(_argv(tmp_path, *extra),), kwargs={'on_ready': urls.append}, daemon=True)
    th.start()
    end = time.time() + 10
    while not urls and time.time() < end:
        time.sleep(0.05)
    assert urls
    return urls[0], th


def _stop(th):
    server.STOP.set()
    th.join(timeout=5)


def test_non_loopback_without_tls_refused(tmp_path, capsys):
    rc = server.main(_argv(tmp_path, '--host', '0.0.0.0'))
    err = capsys.readouterr().err
    assert rc == 2 and '--tls-cert' in err and '--tls-key' in err


def test_cert_without_key_is_usage_error(tmp_path, tls_pair):
    CERT, KEY = tls_pair
    with pytest.raises(SystemExit):
        server.parse_args(_argv(tmp_path, '--tls-cert', CERT))


def test_non_loopback_with_tls_serves_https(tmp_path, tls_pair):
    CERT, KEY = tls_pair
    url, th = _start(tmp_path, '--host', '0.0.0.0', '--tls-cert', CERT, '--tls-key', KEY)
    try:
        assert url.startswith('https://')
        ctx = ssl.create_default_context(cafile=CERT)
        port = int(url.rsplit(':', 1)[1].strip('/'))
        with urllib.request.urlopen(f'https://127.0.0.1:{port}/', timeout=5, context=ctx) as r:
            assert r.status == 200
    finally:
        _stop(th)


def test_loopback_without_tls_still_http(tmp_path):
    url, th = _start(tmp_path)
    try:
        assert url.startswith('http://127.0.0.1:')
        with urllib.request.urlopen(url, timeout=5) as r:
            assert r.status == 200
    finally:
        _stop(th)


def test_tls_context_floor_and_suites(tls_pair):
    CERT, KEY = tls_pair
    ctx = server.make_tls_context(CERT, KEY)
    assert ctx.minimum_version == ssl.TLSVersion.TLSv1_2
    assert ctx.options & ssl.OP_NO_COMPRESSION


def test_plain_http_to_tls_port_logged_server_survives(tmp_path, capsys, tls_pair):
    CERT, KEY = tls_pair
    url, th = _start(tmp_path, '--tls-cert', CERT, '--tls-key', KEY)
    try:
        port = int(url.rsplit(':', 1)[1].strip('/'))
        with socket.create_connection(('127.0.0.1', port), timeout=5) as s:
            s.sendall(b'GET / HTTP/1.1\r\nHost: x\r\n\r\n')
            s.settimeout(3)
            try:
                s.recv(100)
            except OSError:
                pass
        end = time.time() + 5
        err = ''
        while 'TLS handshake failed' not in err and time.time() < end:
            err += capsys.readouterr().err
            time.sleep(0.1)
        assert 'TLS handshake failed' in err
        ctx = ssl.create_default_context(cafile=CERT)
        with urllib.request.urlopen(f'https://127.0.0.1:{port}/', timeout=5, context=ctx) as r:
            assert r.status == 200
    finally:
        _stop(th)


def _other_cert(path):
    """A second self-signed cert (same CN/SAN as the fixture, different key) written to `path`."""
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'localhost')])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]), False)
            .sign(key, hashes.SHA256()))
    Path(path).write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def test_launch_wait_ready_pins_server_cert(tmp_path, tls_pair):
    CERT, KEY = tls_pair
    url, th = _start(tmp_path, '--tls-cert', CERT, '--tls-key', KEY)
    try:
        assert url.startswith('https://')
        assert launch.wait_ready(url, timeout=5, cafile=CERT) is True
        other = tmp_path / 'other.pem'
        _other_cert(other)
        t0 = time.time()
        assert launch.wait_ready(url, timeout=1.5, cafile=str(other)) is False
        assert time.time() - t0 < 6
    finally:
        _stop(th)


def _leaf_cert(cert_path, key_path):
    """Self-signed EC leaf with BasicConstraints(ca=False) naming only a non-probe DNS name."""
    import datetime
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'monitor.example.invalid')])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName('monitor.example.invalid')]), False)
            .sign(key, hashes.SHA256()))
    Path(cert_path).write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    Path(key_path).write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                 serialization.NoEncryption()))


def test_launch_wait_ready_ca_false_leaf_naming_only_public_dns(tmp_path):
    cert, key = tmp_path / 'leaf.pem', tmp_path / 'leaf-key.pem'
    _leaf_cert(cert, key)
    url, th = _start(tmp_path, '--tls-cert', str(cert), '--tls-key', str(key))
    try:
        assert url.startswith('https://')
        assert launch.wait_ready(url, timeout=5, cafile=str(cert)) is True
        other = tmp_path / 'other.pem'
        _other_cert(other)
        assert launch.wait_ready(url, timeout=1.5, cafile=str(other)) is False
    finally:
        _stop(th)


def test_leaf_names_falls_back_to_cryptography(tmp_path, monkeypatch, capsys):
    monkeypatch.delattr(launch.ssl._ssl, '_test_decode_cert', raising=False)
    monkeypatch.setattr(launch, '_LEAF_NAMES_WARNED', False)
    cert, key = tmp_path / 'leaf.pem', tmp_path / 'leaf-key.pem'
    _leaf_cert(cert, key)
    assert launch._leaf_names(cert.read_text(encoding='ascii').strip()) == ['monitor.example.invalid']
    assert capsys.readouterr().err == ''


def test_leaf_names_without_helper_or_cryptography_says_so(tmp_path, monkeypatch, capsys):
    cert, key = tmp_path / 'leaf.pem', tmp_path / 'leaf-key.pem'
    _leaf_cert(cert, key)  # built first: it needs cryptography
    pem = cert.read_text(encoding='ascii').strip()
    monkeypatch.delattr(launch.ssl._ssl, '_test_decode_cert', raising=False)
    monkeypatch.setitem(sys.modules, 'cryptography', None)
    monkeypatch.setattr(launch, '_LEAF_NAMES_WARNED', False)
    assert launch._leaf_names(pem) == []
    assert launch._leaf_names(pem) == []
    err = capsys.readouterr().err
    assert '_test_decode_cert' in err and 'cryptography' in err
    assert len(err.strip().splitlines()) == 1


def test_launch_has_no_unverified_tls():
    src = (HERE.parent / 'launch.py').read_text(encoding='utf-8')
    assert 'check_hostname = False' not in src and 'CERT_NONE' not in src


def test_launch_requires_cert_and_key_together(tmp_path, tls_pair):
    CERT, KEY = tls_pair
    with pytest.raises(SystemExit):
        launch.main(['--tls-cert', CERT, '--state-dir', str(tmp_path), '--no-wait'])


def test_launch_non_loopback_without_tls_child_refuses(tmp_path):
    """The child server exits 2 on a non-loopback host without TLS, so launch fails fast instead of serving plain HTTP."""
    orig = launch.registry_dir
    launch.registry_dir = lambda: tmp_path
    # HOOK-CHANGE-TRIAGE 2026-12-29 the launcher now stops a non-loopback host without TLS (exit 6) before spawning; bypass
    # that gate so the child's own refusal (server.py) is still covered, and it now surfaces its error line. verdict: TEST-WRONG
    orig_lb = launch._is_loopback
    launch._is_loopback = lambda h: True
    try:
        with pytest.raises(SystemExit) as e:
            launch.main(['--host', '0.0.0.0', '--port', '0', '--state-dir', str(tmp_path)])
    finally:
        launch.registry_dir = orig
        launch._is_loopback = orig_lb
    assert 'refusing to bind' in str(e.value)
