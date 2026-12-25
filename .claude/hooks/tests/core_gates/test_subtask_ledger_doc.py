#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Every registered hook that reads or writes the subtask ledger is named in the ledger doc,
and the ledger doc says where the main agent reads the held state (autoclose prints nothing).

The hooks list of `docs/harness/subtask-ledger.md` names the hook and the command that shows the held item.

Run with:
    python3 .claude/hooks/tests/core_gates/test_subtask_ledger_doc.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_subtask_ledger_doc.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, SNAPSHOT_DIR, load_hook  # noqa: E402

IMPORTS_SUBTASKS = re.compile(r"^\s*(?:import\s+subtasks\b|from\s+subtasks\s+import\b)", re.M)


def _registered_hook_files():
    with open(os.path.join(SNAPSHOT_DIR, ".claude", "settings.json"), encoding="utf-8") as fh:
        settings = json.load(fh)
    names = set()
    for groups in settings.get("hooks", {}).values():
        for group in groups:
            for h in group.get("hooks", []):
                args = h.get("args") or []
                if args and args[-1].endswith(".py"):
                    names.add(os.path.basename(args[-1]))
    return sorted(names)


class LedgerDocNamesItsHooks(unittest.TestCase):
    def test_every_hook_importing_subtasks_is_named_in_subtask_ledger_doc(self):
        with open(os.path.join(REPO_ROOT, "docs", "harness", "subtask-ledger.md"), encoding="utf-8") as fh:
            doc = fh.read()
        importers = []
        for name in _registered_hook_files():
            # HOOK-CHANGE-TRIAGE t236: a registered hook outside .claude/hooks (<embargo>/tools/laiath-telemetry, internal only); failure was FileNotFoundError in the snapshot; verdict: TEST-WRONG; evidence: settings.json:23; action: skip registered hooks that are not files of the hooks dir.
            path = os.path.join(HOOKS_DIR, name)
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8", errors="replace") as fh:
                if IMPORTS_SUBTASKS.search(fh.read()):
                    importers.append(name)
        self.assertGreaterEqual(len(importers), 3, "the scan found too few hooks: %s" % importers)
        missing = [n for n in importers if n not in doc]
        self.assertEqual(missing, [], "hooks that use the ledger but are not named in subtask-ledger.md: %s" % missing)


class HeldStateIsDocumented(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE: was `_held_message` unit tests pinning the AUTOCLOSE-HELD systemMessage text; verdict: TEST-WRONG: user-only text no
    # standard requires (silent note). Now the doc names where held state is read and the hook prints no printers.
    def test_doc_names_where_main_reads_the_held_state(self):
        with open(os.path.join(REPO_ROOT, "docs", "harness", "subtask-ledger.md"), encoding="utf-8") as fh:
            doc = fh.read()
        self.assertIn("subtasks.py summary", doc)
        self.assertIn("It prints nothing", doc)
        self.assertNotIn("prints `AUTOCLOSE-HELD", doc)

    # HOOK-CHANGE-TRIAGE hook-message-contract: subtask-autoclose.py dropped its _held_message and _skip_message printers and now prints nothing;
    # failure was "AUTOCLOSE-HELD systemMessage expected from _held_message"; verdict: TEST-WRONG;
    # evidence: the held-state text was user-only and no standard requires it (silent pass rule, hooks-governance section 2); action: tests now pin the absence of both printers.
    def test_hook_has_no_message_printers(self):
        mod = load_hook("subtask-autoclose.py")
        self.assertFalse(hasattr(mod, "_held_message"))
        self.assertFalse(hasattr(mod, "_skip_message"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
