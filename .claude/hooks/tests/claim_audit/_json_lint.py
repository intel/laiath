# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""AST scan shared by the sweep test and the fix tooling: a `json.loads` of one LINE of a JSONL file (a call inside a `for`
loop, inside a `try` whose handlers catch `ValueError`/`JSONDecodeError` but none of `RecursionError`, `Exception`,
`BaseException`) raises RecursionError on a line nested deeper than the parser allows, and takes the whole reader down.
Used by test_claim_sweeps.py (R1-B-3 class: every parser of model-written or ledger lines is total)."""
import ast
import os

TOTAL = {"RecursionError", "Exception", "BaseException"}
CAUGHT = {"ValueError", "JSONDecodeError"}


def _names(handler):
    t = handler.type
    if t is None:
        return {"BaseException"}
    return {x.attr if isinstance(x, ast.Attribute) else getattr(x, "id", "?") for x in (t.elts if isinstance(t, ast.Tuple) else [t])}


def _is_loads(c):
    return (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "loads"
            and getattr(c.func.value, "id", "") == "json")


def offenders(dirs, only=None):
    """[(label, line of the json.loads, line of the first handler)] over the python files under the directories `dirs`
    (absolute; label `<dir name>/<path under it>`)."""
    out = []
    for base in dirs:
        for dp, _dn, fn in os.walk(base):
            if {"tests", "__pycache__"} & set(os.path.relpath(dp, base).split(os.sep)):
                continue
            for f in sorted(fn):
                if not f.endswith(".py") or (only is not None and not only(f)):
                    continue
                p = os.path.join(dp, f)
                try:
                    with open(p, encoding="utf-8") as fh:
                        tree = ast.parse(fh.read())
                except (SyntaxError, OSError, ValueError):
                    continue
                parents = {}
                for n in ast.walk(tree):
                    for ch in ast.iter_child_nodes(n):
                        parents[ch] = n
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Try) or not node.handlers:
                        continue
                    hs = set().union(*[_names(h) for h in node.handlers])
                    if hs & TOTAL or not hs & CAUGHT:
                        continue
                    for b in node.body:
                        for c in ast.walk(b):
                            if _is_loads(c):
                                a, in_for = node, False
                                while a in parents:
                                    a = parents[a]
                                    if isinstance(a, (ast.For, ast.While)):
                                        in_for = True
                                        break
                                    if isinstance(a, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                        break
                                if in_for:
                                    out.append((os.path.basename(base) + "/" + os.path.relpath(p, base), c.lineno, node.handlers[0].lineno))
    return sorted(set(out))
