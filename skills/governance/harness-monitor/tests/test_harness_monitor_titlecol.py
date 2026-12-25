# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Regression: the validation tables keep a readable title column and scroll sideways."""
import re
from pathlib import Path

INDEX = Path(__file__).resolve().parent.parent / 'scripts' / 'static' / 'index.html'


def _css():
    return INDEX.read_text(encoding='utf-8')


def test_title_column_has_min_width():
    assert re.search(r'td\.title\{[^}]*min-width:22em', _css())


def test_table_wrapper_scrolls_sideways():
    m = re.search(r'\n\.tw\{([^}]*)\}', _css())
    assert m and 'overflow-x:auto' in m.group(1) and 'overflow-y:auto' in m.group(1)
