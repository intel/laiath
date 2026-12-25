# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the LAIATH harness scripts."""

from __future__ import annotations

import sys


def configure_encoding() -> None:
    """On Windows, make stdio UTF-8 with replacement of undecodable bytes."""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


configure_encoding()
