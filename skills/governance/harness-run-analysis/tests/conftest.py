# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Route default temp calls of these tests under `<checkout>/.laiath/tmp/run/`."""

# Route every default temp call (pytest basetemp, tempfile) under `<checkout>/.laiath/tmp/run/` (rule: .claude/rules/environment-and-shell.md).
import importlib.util as _ilu
from pathlib import Path as _Path

_spec = _ilu.spec_from_file_location('laiath_tmp', _Path(__file__).resolve().parents[4] / '.laiath' / 'scripts' / 'laiath_tmp.py')
_lt = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_lt)
_lt.use_for_process()
