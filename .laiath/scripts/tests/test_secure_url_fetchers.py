# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""F10/F11/F12: https-only HF endpoint, https-only intake fetcher, loopback-only http for parity and the http probe."""
from __future__ import annotations

import http.server
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import decide  # noqa: E402
import model_intake as mi  # noqa: E402
import model_source as ms  # noqa: E402
import regress_parity as rp  # noqa: E402
from common.secure_url import InsecureRedirect, SecureRedirectHandler, require_secure_url  # noqa: E402


@pytest.mark.parametrize("url", ["https://example.com/x", "http://127.0.0.1:8080/x", "http://localhost/x", "http://[::1]:1/x",
                                 "HTTPS://Example.com"])
def test_require_secure_url_allows(url):
    assert require_secure_url(url) == url


@pytest.mark.parametrize("url", ["http://example.com/x", "http://10.0.0.5:8080/", "ftp://127.0.0.1/x", "file:///etc/passwd",
                                 "example.com/x", ""])
def test_require_secure_url_refuses(url):
    with pytest.raises(ValueError):
        require_secure_url(url)


def test_endpoint_refuses_plain_http_non_loopback(tmp_path):
    with pytest.raises(ms.FetchError) as e:
        ms.endpoint({"HF_ENDPOINT": "http://hf.example.com"})
    assert "HF_ENDPOINT" in str(e.value)
    assert ms.endpoint({"HF_ENDPOINT": "https://hf.example.com/"}) == "https://hf.example.com"
    assert ms.endpoint({}, root=tmp_path) == ms.DEFAULT_ENDPOINT  # yaml-less root: public default only
    assert ms.endpoint({"HF_ENDPOINT": "http://127.0.0.1:9"}) == "http://127.0.0.1:9"  # loopback test server only


def test_mirror_url_never_downgrades():
    with pytest.raises(ValueError):
        ms.mirror_url("https://huggingface.co/org/repo", "http://mirror.example.com")
    assert ms.mirror_url("http://huggingface.co/org/repo", "https://hf-mirror.com") == "https://hf-mirror.com/org/repo"


def test_default_fetcher_refuses_non_https():
    for url in ("http://example.com/m.gguf", "ftp://example.com/m.gguf", "file:///etc/hosts"):
        with pytest.raises(mi.IntakeError) as e:
            mi.default_fetcher(url)
        assert "not https" in str(e.value)


def test_regress_parity_refuses_remote_http():
    assert rp._fetch("http://203.0.113.9:1/metrics") is None  # refused before any socket, observed as unreachable
    with pytest.raises(ValueError):
        rp.post_json("http://203.0.113.9:1/x", {})
    with pytest.raises(ValueError):
        rp.post_chat("http://203.0.113.9:1", "m", "p", 1)
    assert rp.served_model("http://203.0.113.9:1") == "default"


@pytest.fixture
def redirector():
    """Loopback server answering every GET with 302 to the location in `box[0]`; yields (base url, box)."""
    box = ["http://203.0.113.9/x"]

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", box[0])
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_HEAD = do_POST = do_GET

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}/", box
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("target", ["http://203.0.113.9/x?token=secret", "ftp://127.0.0.1/x"])
def test_redirect_downgrade_refused(redirector, target):
    base, box = redirector
    box[0] = target
    opener = ms.make_opener(base, env={}, git=lambda ep: "")
    with pytest.raises(ms.FetchError) as e:
        ms.fetch(base, opener)
    assert e.value.kind == "bad-redirect" and "token=secret" not in str(e.value)
    assert rp._fetch(base) is None
    assert decide.run_probe("http", base) == 1
    with pytest.raises(OSError) as oe:
        rp.post_json(base, {})
    assert "redirect refused" in str(oe.value)


def test_intake_fetcher_refuses_http_redirect_even_loopback():
    h = SecureRedirectHandler()
    h.https_only = True
    req = urllib.request.Request("https://example.com/a")
    with pytest.raises(InsecureRedirect):
        h.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:1/x")
    assert h.redirect_request(req, None, 302, "Found", {}, "https://example.org/b") is not None


def test_redirect_handler_follows_https_and_vets_scheme():
    h = SecureRedirectHandler()
    req = urllib.request.Request("https://example.com/a")
    assert h.redirect_request(req, None, 302, "Found", {}, "https://example.org/b").full_url == "https://example.org/b"
    with pytest.raises(InsecureRedirect):  # https -> http is a downgrade even to loopback
        h.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:1/x")
    with pytest.raises(InsecureRedirect):
        h.redirect_request(req, None, 302, "Found", {}, "http://203.0.113.9/x")


def test_redirect_handler_http_loopback_to_http_loopback_followed():
    h = SecureRedirectHandler()
    req = urllib.request.Request("http://127.0.0.1:2/a")
    assert h.redirect_request(req, None, 302, "Found", {}, "http://localhost:1/x") is not None
    with pytest.raises(InsecureRedirect):
        h.redirect_request(req, None, 302, "Found", {}, "http://203.0.113.9/x")


def test_decide_http_probe_refuses_remote_http():
    assert decide.run_probe("http", "http://203.0.113.9:1/") == 1  # same code as an unreachable target, no crash
    assert decide.run_probe("http", "ftp://127.0.0.1/") == 1
