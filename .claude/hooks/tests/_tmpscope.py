# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Self-cleaning temp scope for a test process.

Importing this module points `tempfile.tempdir` at one fresh directory, so every
`tempfile.mkdtemp()` / `TemporaryDirectory()` the process makes lands under it. The
directory is removed when the process exits, whether or not a test cleaned up after itself.
The directory is made by `laiath_tmp.mkdtemp`, so it lives under `<checkout>/.laiath/tmp/run/` and carries its own
`.laiath/` and `.git/` sentinels. It changes only this process: `os.environ` is untouched, so child processes keep the
TMPDIR they were given.
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile

# `.laiath/scripts` is appended (never first) so no script there can shadow a module the caller imports.
_LIVE_SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".laiath", "scripts"))
if _LIVE_SCRIPTS not in sys.path:
    sys.path.append(_LIVE_SCRIPTS)
import laiath_tmp  # noqa: E402

PREFIX = "hooktest-scratch-"
_OLD_TEMPDIR = tempfile.tempdir
ROOT = laiath_tmp.mkdtemp(PREFIX)
tempfile.tempdir = ROOT


def _cleanup() -> None:
    tempfile.tempdir = _OLD_TEMPDIR
    shutil.rmtree(ROOT, ignore_errors=True)


atexit.register(_cleanup)
