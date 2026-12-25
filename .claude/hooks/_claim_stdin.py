# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The one bounded read of the stdin payload of a claim-audit hook (slice S4 fix pass 1, R1-C-6, DR-S4-26).

A hook payload is one JSON object of a few kilobytes (a tool call, a Stop with the last message). `read_payload` reads at most
`STDIN_MAX_BYTES + 1` bytes of the stream and refuses a longer one with `PayloadTooLarge` (a `ValueError` that carries the first `PREFIX_BYTES` bytes), which every claim hook's stdin handler turns into the
visible `HOOK-ERROR` and an exit 0 (fail open): no hook holds an unbounded payload in memory. The bound is a count of bytes, not a parse
of the payload, so it needs no estimate of what a legitimate payload holds beyond "far less than this". Invalid UTF-8 is replaced, not
refused. Stdlib only.
"""
import json

STDIN_MAX_BYTES = 8 * 1024 * 1024
PREFIX_BYTES = 65536        # the first bytes of a payload over the cap that `PayloadTooLarge` carries (session_id, cwd and tool_name come before the tool input)


class PayloadTooLarge(ValueError):
    """A payload over `STDIN_MAX_BYTES`. A `ValueError` for every hook; the claim-integrity guard reads `prefix` to record a gap (R3-B-4)."""

    def __init__(self, message, prefix=b""):
        super().__init__(message)
        self.prefix = prefix


class EmptyPayload(ValueError):
    """An empty (or whitespace-only) stdin: no hook payload at all, as when the hook is run by hand with `</dev/null`. A `ValueError` for
    every hook; a hook may treat it as no call (claim-main-stop does)."""


def read_payload(stream):
    """The JSON value on the binary `stream`, at most `STDIN_MAX_BYTES` bytes of it. Raises `ValueError` (too long, empty, or not JSON)."""
    raw = stream.read(STDIN_MAX_BYTES + 1)
    if len(raw) > STDIN_MAX_BYTES:
        raise PayloadTooLarge("hook payload is over %d bytes" % STDIN_MAX_BYTES, bytes(raw[:PREFIX_BYTES]))
    if not raw.strip():
        raise EmptyPayload("hook payload is empty")
    return json.loads(raw.decode("utf-8", errors="replace"))
