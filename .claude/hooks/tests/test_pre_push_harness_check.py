#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pre-push-harness-check.py: deny output shape.

`permissionDecisionReason` holds what was blocked plus the exact registration commands / retry
steps (the text Claude reads); `systemMessage` is a short plain notice for the user.

    python -m unittest .claude/hooks/tests/test_pre_push_harness_check.py -v
"""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

hook = load_hook("pre-push-harness-check.py")
PUSH = {"tool_name": "Bash", "tool_input": {"command": "git push origin main"}}
SKILL = ".harness/skills/definitions/new-skill.md"


def _run(payload, **patches):
    buf = io.StringIO()
    # HOOK-CHANGE-TRIAGE self-contained-references 2026-12-22: the hook gained a task-local-id check that reads
    # the real repo; the existing cases pin the skill/binary paths, so it is off here; verdict: ADDED.
    patches.setdefault("find_ref_hits", lambda c, r: [])
    # HOOK-CHANGE-TRIAGE open-source-parity 2026-12-24 verdict: ADDED. The pre-push gate gained an open-source
    # reference scan of the pushed diff; the existing cases pin other paths, so the scan step is off here.
    patches.setdefault("oss_scan_step", lambda c, r: ("pass", []))
    with mock.patch.multiple(hook, **patches), redirect_stdout(buf):
        hook._run(payload)
    out = buf.getvalue().strip()
    return json.loads(out) if out else None


class DenyShapeTests(unittest.TestCase):
    def test_unindexed_skill_denies_with_full_commands(self):
        out = _run(PUSH, get_unpushed_files=lambda r: [SKILL],
                   check_file_in_index=lambda f, r: (False, "skill"))
        hso = out["hookSpecificOutput"]
        self.assertEqual(hso["hookEventName"], "PreToolUse")
        self.assertEqual(hso["permissionDecision"], "deny")
        self.assertNotIn("decision", out)
        # HOOK-CHANGE-TRIAGE hook-message-contract: pre-push-harness-check.py dropped its user-only systemMessage;
        # failure was "KeyError systemMessage"; verdict: TEST-WRONG (pinned the removed user-only notice; the deny/block
        # facts stay asserted on the agent field); evidence: SID-009 M3; action: test edited.
        self.assertNotIn("systemMessage", out)
        self.assertIn("/laiath:add-skill-or-knowledge skill " + SKILL, hso["permissionDecisionReason"])
        self.assertIn("retry the push", hso["permissionDecisionReason"])
        self.assertNotIn("additionalContext", hso)

    def test_timeout_denies_with_full_retry_steps(self):
        def boom(root):
            raise hook.HarnessCheckTimeout("git status timed out")
        out = _run(PUSH, get_unpushed_files=boom)
        hso = out["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny")
        # HOOK-CHANGE-TRIAGE hook-message-contract: pre-push-harness-check.py dropped systemMessage; verdict: TEST-WRONG (SID-009 M3).
        self.assertNotIn("systemMessage", out)
        self.assertIn("timed out", hso["permissionDecisionReason"])
        self.assertIn(".harness/INDEX.md", hso["permissionDecisionReason"])
        self.assertNotIn("additionalContext", hso)

    def test_clean_push_is_silent(self):
        out = _run(PUSH, get_unpushed_files=lambda r: [SKILL],
                   check_file_in_index=lambda f, r: (True, "skill"),
                   find_embargo_binaries=lambda f, r: [])
        self.assertIsNone(out)  # a pass prints nothing and grants no permission

    def test_binary_outside_embargo_denies(self):
        out = _run(PUSH, get_unpushed_files=lambda r: ["tools/x.exe"],
                   find_embargo_binaries=lambda f, r: ["tools/x.exe"])
        hso = out["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny")
        self.assertIn("embargo-binary", hso["permissionDecisionReason"])
        self.assertIn("FILE: tools/x.exe", hso["permissionDecisionReason"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: pre-push-harness-check.py dropped systemMessage; verdict: TEST-WRONG (SID-009 M3).
        self.assertNotIn("systemMessage", out)


class EmbargoBinaryScanTests(unittest.TestCase):
    """find_embargo_binaries on real files: PE/ELF outside embargo/ flagged, embargo/ and data exempt."""

    def test_scan(self):
        import shutil
        import tempfile
        guard = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".laiath", "scripts", "binary_guard.py")
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, ".laiath", "scripts"))
            shutil.copy(guard, os.path.join(td, ".laiath", "scripts", "binary_guard.py"))
            pe = bytes.fromhex("4d5a") + bytes(0x3A) + (0x40).to_bytes(4, "little") + b"PE" + bytes(18)
            files = {"a/tool.bin": pe, "a/lib.elf": bytes.fromhex("7f454c46") + bytes(8), "a/x.dll": b"x",
                     "a/data.npy": bytes.fromhex("934e554d5059"), "a/notes.txt": b"a word: MZ", "embargo/bin/t.exe": pe}
            for rel, data in files.items():
                os.makedirs(os.path.dirname(os.path.join(td, rel)), exist_ok=True)
                with open(os.path.join(td, rel), "wb") as f:
                    f.write(data)
            got = hook.find_embargo_binaries(list(files), td)
            self.assertEqual(sorted(got), ["a/lib.elf", "a/tool.bin", "a/x.dll"])

    def test_missing_guard_returns_empty(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(hook.find_embargo_binaries(["a.exe"], td), [])


class TaskLocalRefTests(unittest.TestCase):
    """HOOK-CHANGE-TRIAGE self-contained-references 2026-12-22 verdict: ADDED. gh pr create|edit text and the push
    range are checked for task-local ids; a missing checker or base ref fails open."""

    def _root(self, td):
        import shutil
        src = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".laiath", "scripts", "ref_lint.py")
        os.makedirs(os.path.join(td, ".laiath", "scripts"))
        shutil.copy(src, os.path.join(td, ".laiath", "scripts", "ref_lint.py"))

    def _pr(self, td, cmd):
        payload = {"tool_name": "Bash", "tool_input": {"command": cmd}}
        return _run(payload, get_unpushed_files=lambda r: [], find_embargo_binaries=lambda f, r: [],
                    find_repo_root=lambda s: td, find_ref_hits=hook.find_ref_hits)

    def test_body_with_decision_id_denies(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._root(td)
            did = "d" + "-foo-bar"
            out = self._pr(td, 'gh pr create --title "Add worktrees" --body "Chosen per %s"' % did)
            hso = out["hookSpecificOutput"]
            self.assertEqual(hso["permissionDecision"], "deny")
            self.assertIn(did, hso["permissionDecisionReason"])
            self.assertLessEqual(len(hso["permissionDecisionReason"].encode()), 1300)

    def test_clean_body_passes_and_body_file_is_read(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._root(td)
            self.assertIsNone(self._pr(td, 'gh pr create --title "Add worktrees" --body "Plain words, see #338"'))
            with open(os.path.join(td, "b.md"), "w", encoding="utf-8") as f:
                f.write("Fixes the leak, tracked as " + "W" + "P12\n")
            out = self._pr(td, "gh pr edit 5 --body-file b.md")
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_missing_checker_fails_open(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(self._pr(td, 'gh pr create --body "per %s"' % ("d" + "-foo-bar")))


FAKE_SCANNER = """import os, sys
mode = os.environ.get("LAIATH_OSS_SCAN_ROLLOUT", "block")
print("ref: a.md:3: flavour-word [flavour] block")
print("scan_refs: surface=prepush")
sys.exit(1 if mode == "block" else 0)
"""


class OssScanStepTests(unittest.TestCase):
    """HOOK-CHANGE-TRIAGE open-source-parity 2026-12-24 verdict: ADDED. The scan step of the pushed diff:
    clean passes, a hit denies under rollout block and warns under rollout warn, a missing base prints WARN,
    an absent scanner fails open and a scanner error fails closed."""

    def _root(self, td, body=FAKE_SCANNER):
        d = os.path.join(td, ".laiath", "scripts")
        os.makedirs(d)
        if body is not None:
            with open(os.path.join(d, "scan_refs.py"), "w", encoding="utf-8") as f:
                f.write(body)

    def _step(self, td, rollout, base_exists=True):
        env = {"LAIATH_OSS_SCAN_ROLLOUT": rollout} if rollout else {}
        with mock.patch.dict(os.environ, env), mock.patch.object(hook, "_ref_exists", lambda b, r: base_exists), \
                mock.patch.object(hook, "resolve_ref_base", lambda r: "up/main"):
            return hook.oss_scan_step("git push origin x", td)

    def test_clean_diff_passes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._root(td, "print('scan_refs: findings=0')\n")
            self.assertEqual(self._step(td, "block"), ("pass", []))

    def test_hit_blocks_under_block_and_warns_under_warn(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._root(td)
            verdict, lines = self._step(td, "block")
            self.assertEqual(verdict, "deny")
            self.assertIn("ref: a.md:3: flavour-word [flavour] block", lines)
            verdict, lines = self._step(td, "warn")
            self.assertEqual(verdict, "warn")
            self.assertTrue(any(ln.startswith("ref: a.md") for ln in lines))

    def test_run_denies_and_warn_is_visible_context(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            kw = dict(get_unpushed_files=lambda r: [], find_embargo_binaries=lambda f, r: [],
                      find_repo_root=lambda s: td)
            out = _run(PUSH, oss_scan_step=lambda c, r: ("deny", ["ref: a.md:3: x [flavour] block"]), **kw)
            hso = out["hookSpecificOutput"]
            self.assertEqual(hso["permissionDecision"], "deny")
            self.assertIn("oss-ref", hso["permissionDecisionReason"])
            self.assertLessEqual(len(hso["permissionDecisionReason"].encode()), 1300)
            out = _run(PUSH, oss_scan_step=lambda c, r: ("warn", ["WARN: base ref up/main not found"]), **kw)
            hso = out["hookSpecificOutput"]
            self.assertNotIn("permissionDecision", hso)
            self.assertIn("WARN: base ref up/main not found", hso["additionalContext"])

    def test_warn_survives_unindexed_skill_deny(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            out = _run(PUSH, get_unpushed_files=lambda r: [SKILL], find_embargo_binaries=lambda f, r: [],
                       find_repo_root=lambda s: td, check_file_in_index=lambda f, r: (False, "skill"),
                       oss_scan_step=lambda c, r: ("warn", ["WARN: base ref up/main not found"]))
            hso = out["hookSpecificOutput"]
            self.assertEqual(hso["permissionDecision"], "deny")
            self.assertIn("base ref", hso["permissionDecisionReason"])
            self.assertLessEqual(len(hso["permissionDecisionReason"].encode()), 1300)

    def test_missing_base_prints_warn(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._root(td)
            verdict, lines = self._step(td, "block", base_exists=False)
            self.assertEqual(verdict, "warn")
            self.assertTrue(lines[0].startswith("WARN: base ref up/main not found"))

    def test_absent_scanner_fails_open_and_error_fails_closed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._root(td, None)
            self.assertEqual(self._step(td, "block"), ("pass", []))
        with tempfile.TemporaryDirectory() as td:
            self._root(td, "import sys\nprint('bad catalog', file=sys.stderr)\nsys.exit(2)\n")
            verdict, lines = self._step(td, "warn")
            self.assertEqual(verdict, "deny")
            self.assertIn("bad catalog", lines[0])

    def test_non_push_is_not_scanned(self):
        self.assertEqual(hook.oss_scan_step("gh pr create --title x", os.getcwd()), ("pass", []))


class EmbargoIndexProbeTests(unittest.TestCase):
    """HOOK-CHANGE-TRIAGE open-source-parity 2026-12-24 verdict: ADDED. The embargo index probe goes through
    laiath_resolve.embargo_path; with no embargo directory it prints nothing and finds no index."""

    def test_absent_embargo_prints_nothing(self):
        import shutil
        import tempfile
        src = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".laiath", "scripts", "laiath_resolve.py")
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, ".laiath", "scripts"))
            shutil.copy(src, os.path.join(td, ".laiath", "scripts", "laiath_resolve.py"))
            buf = io.StringIO()
            with redirect_stdout(buf):
                got = hook.check_file_in_index("embargo/.harness/skills/definitions/x.yaml", td)
            self.assertEqual(buf.getvalue(), "")
            self.assertEqual(got[0], False)
            self.assertEqual(hook._index_path("embargo/.harness/INDEX.md", td), "")
            os.makedirs(os.path.join(td, "embargo", ".harness"))
            with open(os.path.join(td, "embargo", ".harness", "INDEX.md"), "w", encoding="utf-8") as f:
                f.write("x\n")
            self.assertTrue(hook._index_path("embargo/.harness/INDEX.md", td).endswith("INDEX.md"))

    def test_resolver_absent_falls_back_to_plain_path(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(hook._index_path("embargo/.harness/INDEX.md", td),
                             os.path.join(td, "embargo/.harness/INDEX.md"))
            self.assertEqual(hook.resolve_ref_base(td), hook.REF_BASE)


class InstructionEditGuardTests(unittest.TestCase):
    """Instruction-file edit guard: the table, the rule file and the budget manifest agree; the push check prints
    the test list. Positive control: a path outside every row yields nothing."""

    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

    def _rule_paths(self):
        text = open(os.path.join(self.ROOT, ".claude", "rules", "instruction-file-edits.md"), encoding="utf-8").read()
        fm = text.split("---", 2)[1]
        import re
        return re.findall(r'^\s+-\s+"([^"]+)"', fm, re.M)

    # HOOK-CHANGE-TRIAGE 2026-12-24: the two JSON reads below built a live `.claude/hooks` path, which the snapshot-bypass guard
    # (meta/test_runner_manifest.py) flags; they now read the snapshot HOOKS_DIR; verdict: TEST-WRONG.
    def _table(self):
        with open(os.path.join(HOOKS_DIR, "instruction-edit-tests.json"), encoding="utf-8") as fh:
            return json.load(fh)["rows"]

    def _budget(self):
        with open(os.path.join(HOOKS_DIR, "injection-budget.json"), encoding="utf-8") as fh:
            return json.load(fh)

    def test_rule_paths_equal_table_globs_and_cover_budget_files(self):
        globs = [g for row in self._table() for g in row["globs"]]
        self.assertEqual(sorted(self._rule_paths()), sorted(globs))
        res = [hook._glob_re(g) for g in self._rule_paths()]
        budget = self._budget()
        files = [e["file"] for e in budget["always_loaded"]["files"]] + [e["file"] for e in budget["path_scoped"]["files"]]
        files += [".claude/hooks/" + h["hook"] for h in budget["hooks"]]
        for f in files:
            self.assertTrue(any(r.match(f) for r in res), f"{f} matches no rule path")
        self.assertFalse(any(r.match("docs/harness/x.md") for r in res))  # control: an unlisted path is not matched

    def test_instruction_tests_for_claude_md_agent_card_and_hook(self):
        claude = hook.instruction_tests(["CLAUDE.md"])
        self.assertIn("core_gates/test_injection_budget.py", claude[0][0])
        self.assertIn("docs/harness/hook-injection-methodology.md", claude[0][1])
        card = hook.instruction_tests([".claude/agents/plan.md"])
        self.assertIn("meta/test_runner_manifest.py", card[0][0])
        self.assertIn("docs/harness/executor-vs-runner.md", card[0][1])
        src = hook.instruction_tests([".claude/hooks/session-start.py"])
        self.assertEqual(src[0][0], ["core_gates/test_session_start_size.py"])
        self.assertEqual(hook.instruction_tests(["laiath/crates/x.rs"]), [])

    def test_lines_and_deny_text_carry_the_commands(self):
        lines = hook.instruction_lines(["CLAUDE.md"])
        self.assertIn("python3 .claude/hooks/tests/run_tests.py --file core_gates/test_rule_card.py", lines)
        # HOOK-CHANGE-TRIAGE 2026-12-24: run_tests.py rejects a `.laiath/scripts/tests` path (not a manifest key); verdict: HOOK-WRONG; those two print a pytest command.
        card = hook.instruction_lines([".claude/agents/plan.md"])
        self.assertIn("python3 -m pytest -q .laiath/scripts/tests/test_agent_definitions.py", card)
        self.assertFalse([ln for ln in card if "run_tests.py --file .laiath/" in ln])
        out = _run(PUSH, get_unpushed_files=lambda r: ["CLAUDE.md", SKILL],
                   check_file_in_index=lambda f, r: (f == "CLAUDE.md", "skill"))
        reason = out["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("run_tests.py --file core_gates/test_injection_budget.py", reason)

    def test_clean_push_with_instruction_file_stays_silent(self):
        out = _run(PUSH, get_unpushed_files=lambda r: ["CLAUDE.md"],
                   check_file_in_index=lambda f, r: (True, ""), find_embargo_binaries=lambda f, r: [])
        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main()
