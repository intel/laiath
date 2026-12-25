# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest setup for live_capture tests: flat imports and byte-exact fixture access."""
import sys
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parent.parent
if str(SKILL_DIR) not in sys.path[:1]:
    sys.path.insert(0, str(SKILL_DIR))

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def fixture_bytes():
    def read(relpath):
        return (FIXTURES / relpath).read_bytes()

    return read

# Route every default temp call (pytest basetemp, tempfile) under `<checkout>/.laiath/tmp/run/` (rule: .claude/rules/environment-and-shell.md).
import importlib.util as _ilu
from pathlib import Path as _Path

_spec = _ilu.spec_from_file_location('laiath_tmp', _Path(__file__).resolve().parents[4] / '.laiath' / 'scripts' / 'laiath_tmp.py')
_lt = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_lt)
_lt.use_for_process()
