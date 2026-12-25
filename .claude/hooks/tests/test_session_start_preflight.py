# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""session-start.py <preflight-check> block: the package check runs in the project
interpreter (a subprocess), never by in-process import under `python -I -S`."""
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hookharness import load_hook  # noqa: E402

HOOK = Path(__file__).resolve().parent.parent / "session-start.py"
OK_INFO = {"version": "3.12", "exe": "x", "yaml": True, "jsonschema": True, "pytest": True}


def _check(info, cargo="/usr/bin/cargo", headless=False):
    mod = load_hook("session-start.py")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with mock.patch.object(mod, "_probe_interpreter", return_value=("py", info)), \
                mock.patch.object(mod.shutil, "which", return_value=cargo), \
                mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1" if headless else ""}):
            return mod._check_preflight(root)


class PreflightUnit(unittest.TestCase):
    def test_all_present_is_ok(self):
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: was startswith("OK"); the pass-notification block is dropped on purpose (silent when nothing is missing); evidence: session-start.py _check_preflight returns "".
        self.assertEqual(_check(OK_INFO), "")

    def test_missing_yaml_is_stop(self):
        out = _check({**OK_INFO, "yaml": False})
        self.assertIn("STOP", out)
        self.assertIn("pyyaml", out)
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: was "do not start task work"; the instruction is now one NEXT line; evidence: session-start.py _check_preflight.
        self.assertIn("NEXT: install by hand from", out)

    def test_missing_package_without_venv_is_stop_and_names_the_venv(self):
        out = _check({**OK_INFO, "yaml": False})
        self.assertIn("STOP", out)
        self.assertIn("(workspace '.venv' not initialized)", out)

    def test_old_python_is_stop(self):
        self.assertIn("STOP", _check({**OK_INFO, "version": "3.9"}))

    def test_llguidance_submodule_is_not_checked(self):
        out = _check(OK_INFO)          # no laiath/third_party/llguidance in the temp root
        self.assertEqual(out, "")
        self.assertNotIn("llguidance", out)

    def test_pytest_and_cargo_only_warn(self):
        out = _check({**OK_INFO, "pytest": False}, cargo=None)
        self.assertNotIn("STOP", out)
        self.assertIn("pytest", out)
        self.assertIn("cargo", out)

    def test_missing_pypdf_and_requests_only_warn(self):
        out = _check({**OK_INFO, "pypdf": False, "requests": False}, cargo=None)
        self.assertNotIn("STOP", out)
        self.assertIn("pypdf", out)
        self.assertIn("requests", out)
        self.assertNotIn("pypdf", _check(OK_INFO, cargo=None))      # an older probe result without the keys stays silent

    def test_missing_cargo_is_a_box_gap_never_a_start_blocker(self):
        """G1 (telemetry 20261110): a [close] cargo line under STOP told the agent to close what no script installs."""
        out = _check({**OK_INFO, "yaml": False}, cargo=None)
        self.assertIn("STOP", out)                                  # the package gaps still stop
        cargo = [ln for ln in out.splitlines() if "'cargo'" in ln]
        self.assertEqual(len(cargo), 1, out)
        self.assertIn("[box]", cargo[0])
        self.assertNotIn("[manual]", cargo[0])
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: was "never a start blocker" paragraph; the cargo line now says it matters only when the task builds here; evidence: session-start.py cargo warn text.
        self.assertIn("matters only when the task builds here", out)
        self.assertNotIn("STOP", _check(OK_INFO, cargo=None))        # alone it stays a warning block

    def test_probe_failure_is_unchecked_not_stop(self):
        out = _check(None)
        self.assertIn("unchecked", out)
        self.assertNotIn("STOP", out)


class PreflightGapClass(unittest.TestCase):
    """Each STOP gap carries a class: [manual] (the user installs it by hand from the install guide) or [ask] (credential, secret, resource access or
    authorization: shown to the user). The STOP sentence no longer tells the agent to
    show every gap to the user and wait."""

    def _gap_lines(self, out):
        return [ln for ln in out.splitlines() if ln.startswith("  - ")]

    def test_every_stop_gap_line_has_a_class(self):
        out = _check({**OK_INFO, "yaml": False, "version": "3.9", "pytest": False},
                     cargo=None)
        self.assertIn("STOP", out)
        lines = self._gap_lines(out)
        self.assertEqual(len(lines), 4, out)
        for ln in lines:
            self.assertRegex(ln, r"^  - (\(warning\) )?\[(manual|ask|box)\] ", ln)

    def test_package_gaps_are_manual_with_the_guide(self):
        out = _check({**OK_INFO, "yaml": False})
        self.assertNotIn("llguidance", out)
        self.assertIn("  - [manual] Package 'pyyaml' is missing from 'py'", out)
        self.assertIn("docs/setup/PREFLIGHT_GUIDE.md", out)
        self.assertNotIn("-m pip install", out)

    def test_old_python_is_ask(self):
        out = _check({**OK_INFO, "version": "3.9"})
        self.assertIn("  - [ask] Python 3.9 at 'py' is too old", out)

    def test_manual_only_stop_installs_nothing_and_points_to_the_guide(self):
        """Policy: no script, hook or agent installs; the block names the manual install guide."""
        out = _check({**OK_INFO, "yaml": False})
        self.assertIn("STOP", out)
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: was "Installation is manual only"; the NEXT line says "run no install command"; evidence: session-start.py.
        self.assertIn("run no install command", out)
        self.assertIn("docs/setup/PREFLIGHT_GUIDE.md (", out)
        for absent in ("bootstrap_env", "--approved", "ask first", "--user-only-reason authorization", "close the gaps yourself"):
            self.assertNotIn(absent, out)

    def test_headless_stop_installs_into_venv_and_continues(self):
        """harness-test-formal #10: headless session 0 ended at a jsonschema STOP; headless now closes [manual] gaps itself."""
        out = _check({**OK_INFO, "jsonschema": False, "pypdf": False}, cargo=None, headless=True)
        self.assertIn("STOP", out)
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: headless text cut to one sentence plus the command (CLAUDE.md pre-flight bullet owns the rest); evidence: session-start.py _headless_install_instruction.
        self.assertRegex(out, r"run `(\./tools/setup/bootstrap_env\.sh|tools\\setup\\bootstrap_env\.bat) --approved`")
        self.assertIn("under '## Environment installs'", out)
        self.assertNotIn("Installation is manual only", out)
        self.assertNotIn("end the run early and report the missing items", out)

    def test_headless_stop_with_venv_skips_venv_creation(self):
        mod = load_hook("session-start.py")
        out = mod._headless_install_instruction(Path("."), True, ["jsonschema"], False)
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: the per-gap "(missing now: ...)" detail is dropped; the instruction is one sentence plus the command.
        self.assertNotIn("create .venv", out)
        self.assertIn("--approved", out)

    def test_headless_ask_only_stop_ends_the_run(self):
        out = _check({**OK_INFO, "version": "3.9"}, headless=True)
        self.assertIn("STOP", out)
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: was "cannot be closed without a user: end the run early"; the one-sentence form uses "; end the run early"; evidence: session-start.py _headless_install_instruction.
        self.assertIn("cannot be closed without a user; end the run early", out)
        self.assertNotIn("bootstrap_env", out)

    def test_headless_warning_only_installs_the_warning_packages(self):
        out = _check({**OK_INFO, "pypdf": False}, headless=True)
        self.assertNotIn("STOP", out)
        self.assertIn("(work may continue)", out)
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: "(missing now: ...)" dropped; the command still names the bootstrap script.
        self.assertIn("bootstrap_env", out)
        self.assertNotIn("bootstrap_env", _check({**OK_INFO, "pypdf": False}))   # interactive stays manual

    def test_stop_with_ask_gap_shows_only_ask_gaps(self):
        out = _check({**OK_INFO, "yaml": False, "version": "3.9"})
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: was "show the user only the [ask] gaps"; now "[ask] gaps go to the user."
        self.assertIn("[ask] gaps go to the user", out)
        self.assertNotIn("No [ask] gap is listed", out)

    def test_warning_only_block_keeps_its_head(self):
        out = _check({**OK_INFO, "pytest": False}, cargo=None)
        self.assertNotIn("STOP", out)
        self.assertIn("[PRE-FLIGHT NOTICE] Environment warnings (work may continue):", out)
        self.assertNotIn("[ask]", out)

    def test_ok_block_has_no_class_text(self):
        out = _check(OK_INFO)
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: was startswith("OK"); the OK block is dropped (empty string).
        self.assertEqual(out, "")
        self.assertNotIn("[manual]", out)
        self.assertNotIn("[ask]", out)


@unittest.skipIf(os.name == "nt", "stub interpreter is a POSIX shell script")
class PreflightUnderIsolatedMode(unittest.TestCase):
    """Run the hook the way settings.json does (`python -I -S hook`) with a stub
    project interpreter that reports every package present. The old in-process
    import could not see packages under -S and reported them missing."""

    def test_uses_project_interpreter_not_in_process_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "laiath" / "third_party" / "llguidance"
            d.mkdir(parents=True)
            (d / "Cargo.toml").write_text("", encoding="utf-8")
            stub = root / ".venv" / "bin" / "python"
            stub.parent.mkdir(parents=True)
            stub.write_text("#!/bin/sh\necho '" + json.dumps(OK_INFO) + "'\n", encoding="utf-8")
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
            env = os.environ.copy()
            for k in ("LAIATH_HEADLESS_GOAL", "CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE"):
                env.pop(k, None)
            env["CLAUDE_PROJECT_DIR"] = str(root)
            # HOOK-CHANGE-TRIAGE 2026-12-24 verdict: TEST-WRONG: the case asserts "nothing missing", but the real PATH of a box without cargo on it adds a cargo box line; a stub cargo makes the fixture box-independent; evidence: session-start.py _check_preflight shutil.which("cargo").
            bindir = root / "bin"
            bindir.mkdir()
            cargo = bindir / "cargo"
            cargo.write_text("#!/bin/sh\n", encoding="utf-8")
            cargo.chmod(cargo.stat().st_mode | stat.S_IXUSR)
            env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
            r = subprocess.run(
                [sys.executable, "-I", "-S", str(HOOK)], input=json.dumps({"source": "startup"}),
                capture_output=True, text=True, env=env, encoding="utf-8", cwd=root)
        self.assertEqual(r.returncode, 0, r.stderr)
        ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
        # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: was a regex on the <preflight-check> block; the block is omitted when nothing is missing; evidence: session-start.py main (preflight OK dropped), CLAUDE.md pre-flight bullet.
        self.assertNotIn("<preflight-check>", ctx)
        self.assertNotIn("pyyaml", ctx)
        self.assertNotIn("jsonschema", ctx)
        self.assertNotIn("STOP", ctx)


@unittest.skipIf(os.name == "nt", "stub interpreter is a POSIX shell script")
class HeadlessApprovalsBlock(unittest.TestCase):
    """A headless session gets one <headless-approvals> block (approve-and-record rule, credential and secret still end the run,
    final-report duty); an interactive session gets none."""

    def _context(self, headless):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "laiath" / "third_party" / "llguidance"
            d.mkdir(parents=True)
            (d / "Cargo.toml").write_text("", encoding="utf-8")
            stub = root / ".venv" / "bin" / "python"
            stub.parent.mkdir(parents=True)
            stub.write_text("#!/bin/sh\necho '" + json.dumps(OK_INFO) + "'\n", encoding="utf-8")
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
            env = os.environ.copy()
            for k in ("LAIATH_HEADLESS_GOAL", "CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE"):
                env.pop(k, None)
            if headless:
                env["LAIATH_HEADLESS_GOAL"] = "1"
            env["CLAUDE_PROJECT_DIR"] = str(root)
            r = subprocess.run(
                [sys.executable, "-I", "-S", str(HOOK)], input=json.dumps({"source": "startup"}),
                capture_output=True, text=True, env=env, encoding="utf-8", cwd=root)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]

    def test_headless_block_states_the_rule_and_the_report_duty(self):
        ctx = self._context(True)
        block = ctx.split("<headless-approvals>\n", 1)[1].split("</headless-approvals>", 1)[0]
        self.assertIn("INFRA-ABORT user-only", block)
        self.assertIn("decide.py approvals", block)
        self.assertIn("## Headless approvals", block)
        self.assertIn("--mark-reviewed", block)
        self.assertLessEqual(len(block.encode("utf-8")), 1300)
        for line in block.splitlines():
            self.assertLessEqual(len(line.encode("utf-8")), 400, line)

    def test_interactive_session_has_no_block(self):
        self.assertNotIn("<headless-approvals>", self._context(False))


if __name__ == "__main__":
    unittest.main()
