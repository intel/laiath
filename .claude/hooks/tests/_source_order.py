# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Helper for tests that pin source order: the text of one top-level function.

A check that a hook calls a helper must look inside the function that has to make the call, not at the whole file:
a `def` line, a comment or an unrelated function that mentions the call would satisfy a whole-file `assertIn`.

    body = def_body(source, "main")
    assertIn("if _live_children_now(p)", body)
"""
from __future__ import annotations

import ast


def def_body(source: str, name: str) -> str:
    """The text of top-level `def name` (decorators excluded) up to the next top-level def or class.

    Raises LookupError when the module has no top-level function `name`."""
    lines = source.splitlines()
    nodes = ast.parse(source).body
    for i, node in enumerate(nodes):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            nxt = next((n for n in nodes[i + 1:] if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))), None)
            end = (min([nxt.lineno, *(d.lineno for d in nxt.decorator_list)]) - 1) if nxt else len(lines)
            return "\n".join(lines[node.lineno - 1:end])
    raise LookupError("no top-level def %r" % name)
