# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""TLS-on-every-non-localhost-socket helper (Intel TLS BKM CT-35): https always, http only for loopback hosts."""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request

LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")


def require_secure_url(url: str) -> str:
    """Return `url` when it is `https://`, or `http://` to a loopback host; else raise ValueError (no network access)."""
    u = urllib.parse.urlsplit(url or "")
    scheme = u.scheme.lower()
    if scheme == "https":
        return url
    host = (u.hostname or "").lower()
    if scheme == "http" and host in LOOPBACK_HOSTS:
        return url
    raise ValueError(f"refusing non-TLS URL (scheme {scheme or 'none'!r}, host {host or 'none'!r}): use https://, "
                     "or http:// only for 127.0.0.1, ::1, localhost")


class InsecureRedirect(urllib.error.URLError):
    """A redirect target refused by the scheme rule (an OSError, so existing network-failure handlers classify it)."""


class SecureRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Apply `require_secure_url` to every redirect target, so a redirect cannot downgrade to plain http."""

    https_only = False  # True: a redirect to http:// is refused even for loopback

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            new = urllib.parse.urlsplit(newurl)
            if urllib.parse.urlsplit(req.full_url).scheme.lower() == "https" and new.scheme.lower() == "http":
                raise ValueError(f"refusing https to http redirect downgrade (scheme 'http', host {(new.hostname or 'none')!r})")
            require_secure_url(newurl)
            if self.https_only and urllib.parse.urlsplit(newurl).scheme.lower() != "https":
                raise ValueError(f"refusing non-https redirect (scheme {urllib.parse.urlsplit(newurl).scheme.lower()!r}, "
                                 f"host {(urllib.parse.urlsplit(newurl).hostname or 'none')!r})")
        except ValueError as e:  # the message names scheme and host only, never the query string
            raise InsecureRedirect(f"redirect refused: {e}") from None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def secure_opener(*handlers):
    """`urllib.request.build_opener` whose redirects are vetted by `SecureRedirectHandler`."""
    return urllib.request.build_opener(SecureRedirectHandler(), *handlers)
