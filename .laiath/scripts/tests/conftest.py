# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Route every default temp call of the script tests (pytest basetemp, tempfile) under `<checkout>/.laiath/tmp/run/`."""

import sys
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import laiath_tmp  # noqa: E402

laiath_tmp.use_for_process()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _scrub_session_ids(monkeypatch):
    """A known session id makes the task pointer session-scoped (`.laiath/.sessions/<sid>.task`); script tests build the
    legacy `.current-task` fixture, so the ambient Claude Code session id must not leak into them or their child processes."""
    for var in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID"):
        monkeypatch.delenv(var, raising=False)
