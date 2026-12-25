# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Developer identity recording for the LAIATH harness."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from .paths import DIR_WORKFLOW, FILE_DEVELOPER, get_repo_root


def init_developer(name: str, root: Path | None = None) -> bool:
    """Record `name` as the developer in `.laiath/.developer`."""
    name = (name or "").strip()
    if not name:
        print("Error: developer name is empty", file=sys.stderr)
        return False

    base = Path(root) if root is not None else get_repo_root()
    target = base / DIR_WORKFLOW / FILE_DEVELOPER
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"name={name}\ninitialized_at={stamp}\n", encoding="utf-8")
    except OSError as exc:
        print(f"Error: cannot write {target}: {exc}", file=sys.stderr)
        return False

    print(f"Developer initialized: {name}")
    print(f"  {target}")
    return True
