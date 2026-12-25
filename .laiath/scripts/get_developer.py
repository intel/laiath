#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Print the saved developer name; exit 1 when none has been recorded yet."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.paths import get_developer  # noqa: E402

_MISSING_NOTICE = "Developer not initialized"


def report(name):
    """Send ``name`` (or the missing notice) to the right stream; return the exit status."""
    if name:
        sys.stdout.write(f"{name}\n")
        return 0
    sys.stderr.write(f"{_MISSING_NOTICE}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(report(get_developer()))
