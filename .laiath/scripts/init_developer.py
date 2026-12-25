#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Record the developer name: init_developer.py <name>."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.developer import init_developer  # noqa: E402
from common.paths import get_developer  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: {Path(sys.argv[0]).name} <developer-name>")
        return 1
    existing = get_developer()
    if existing:
        print(f"Developer already initialized: {existing}")
        return 0
    return 0 if init_developer(sys.argv[1]) else 1


if __name__ == "__main__":
    sys.exit(main())
