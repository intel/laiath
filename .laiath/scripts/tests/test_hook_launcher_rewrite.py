# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for .laiath/scripts/hook_launcher_rewrite.py (stdlib unittest).

Run directly: python3 .laiath/scripts/tests/test_hook_launcher_rewrite.py
"""

import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "hook_launcher_rewrite.py"
REPO_SETTINGS = HERE.parents[2] / ".claude" / "settings.json"

OLD_LAUNCHER = (
    "sh -c 'command -v python >/dev/null && exec python \"$@\" || exec python3 \"$@\"' _ "
)
DIR_A = '${CLAUDE_PROJECT_DIR}/.claude/hooks/a.py'
DIR_B = '${CLAUDE_PROJECT_DIR}/.claude/hooks/b.py'
DIR_C = '${CLAUDE_PROJECT_DIR}/.claude/hooks/c.py'

# Shell-form commands that each hold exactly one forbidden token.
TOKEN_COMMANDS = {
    "sh -c": "sh -c true",
    "exec ": "exec true",
    "/dev/null": "true /dev/null",
    "command -v": "command -v true",
    '"$@"': 'true "$@"',
    "&&": "true && true",
    "||": "true || true",
    "2>&1": "true 2>&1",
}

# Exec-form `command` values other than `python` (paths here; bare names in their own test).
BAD_EXEC_COMMANDS = [
    "/usr/bin/python",
    "C:\\Python\\python.exe",
    "${CLAUDE_PROJECT_DIR}/.venv/bin/python",
]


# Exec-form args (command is `python`) that are not -I -S (or -I) plus one hook path
# starting with ${CLAUDE_PROJECT_DIR}.
BAD_EXEC_ARGS = {
    "relative path": [".claude/hooks/x.py"],
    "relative path after flags": ["-I", "-S", ".claude/hooks/x.py"],
    "empty args": [],
    "-c code": ["-c", "pass"],
    "-c code after flags": ["-I", "-S", "-c", "pass"],
    "flags only": ["-I", "-S"],
    "-I only": ["-I"],
    "no flags": [DIR_A],
    "two paths": ["-I", "-S", DIR_A, DIR_B],
    "flag after path": ["-I", DIR_A, "-S"],
    "flags in wrong order": ["-S", "-I", DIR_A],
    "-S alone": ["-S", DIR_A],
    "repeated flag": ["-I", "-I", DIR_A],
    "unknown flag": ["-I", "-E", DIR_A],
    "absolute machine path": ["-I", "-S", "/abs/.claude/hooks/x.py"],
    "variable prefix not at start": ["-I", "-S", "x/${CLAUDE_PROJECT_DIR}/a.py"],
    "non-string element": ["-I", "-S", 7],
}


def _entry(command):
    return {"type": "command", "command": command, "timeout": 10}


def _exec_entry(path, flags=("-I", "-S"), timeout=10):
    return {
        "type": "command",
        "command": "python",
        "args": [*flags, path],
        "timeout": timeout,
    }


def _fixture(extra=None):
    hooks = [
        _entry(f'{OLD_LAUNCHER}-I -S "{DIR_A}"'),
        _entry(f'{OLD_LAUNCHER}-I "{DIR_B}"'),
        _entry(f'python -I -S "{DIR_C}"'),
    ]
    if extra:
        hooks.extend(extra)
    return {
        "env": {"K": "V"},
        "enabledPlugins": {"p": True},
        "hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": hooks}]},
    }


def _hooks(data):
    return [h for ev in data["hooks"].values() for m in ev for h in m["hooks"]]


def _load_module():
    spec = importlib.util.spec_from_file_location("hook_launcher_rewrite", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(*args, **kwargs):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        **kwargs,
    )


class HookLauncherRewriteTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=str(HERE))
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _write(self, data, name="settings.json"):
        p = self.tmp / name
        p.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n")
        return p

    # write mode

    def test_rewrite_produces_exact_exec_form(self):
        p = self._write(_fixture())
        self.assertEqual(_run("--check", p).returncode, 1)
        r = _run(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("rewritten: 3", r.stdout)
        hooks = _hooks(json.loads(p.read_text()))
        self.assertEqual(
            hooks,
            [
                _exec_entry(DIR_A, ("-I", "-S"), 10),
                _exec_entry(DIR_B, ("-I",), 10),
                _exec_entry(DIR_C, ("-I", "-S"), 10),
            ],
        )
        for h in hooks:
            self.assertEqual(list(h), ["type", "command", "args", "timeout"])
        self.assertEqual(_run("--check", p).returncode, 0)

    def test_rewrite_keeps_timeout_and_other_keys(self):
        data = _fixture()
        data["hooks"]["PreToolUse"][0]["hooks"][0]["timeout"] = 77
        p = self._write(data)
        self.assertEqual(_run(p).returncode, 0)
        out = json.loads(p.read_text())
        self.assertEqual(_hooks(out)[0]["timeout"], 77)
        self.assertEqual(out["env"], data["env"])
        self.assertEqual(out["enabledPlugins"], data["enabledPlugins"])
        self.assertEqual(out["hooks"]["PreToolUse"][0]["matcher"], "Bash")

    def test_second_run_is_idempotent(self):
        p = self._write(_fixture())
        self.assertEqual(_run(p).returncode, 0)
        first = p.read_bytes()
        r = _run(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("rewritten: 0", r.stdout)
        self.assertEqual(p.read_bytes(), first)
        self.assertEqual(_run("--check", p).returncode, 0)

    def test_exec_form_entry_is_left_alone(self):
        keep = _exec_entry(DIR_A, ("-I",), 5)
        p = self._write(_fixture([keep]))
        self.assertEqual(_run(p).returncode, 0)
        self.assertEqual(_hooks(json.loads(p.read_text()))[-1], keep)

    def test_non_python_command_is_skipped(self):
        other = "bash /x/other.sh"
        p = self._write(_fixture([_entry(other)]))
        r = _run(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"skipped: {other}", r.stderr)
        self.assertIn("rewritten: 3", r.stdout)
        self.assertEqual(_hooks(json.loads(p.read_text()))[-1]["command"], other)

    # --check

    def test_check_writes_nothing(self):
        p = self._write(_fixture())
        before = p.read_bytes()
        self.assertEqual(_run("--check", p).returncode, 1)
        self.assertEqual(p.read_bytes(), before)

    def test_check_flags_each_shell_token(self):
        for token, cmd in TOKEN_COMMANDS.items():
            with self.subTest(token=token):
                p = self._write(
                    {"hooks": {"Stop": [{"hooks": [_entry(cmd)]}]}}, "tok.json"
                )
                r = _run("--check", p)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn(cmd, r.stderr)

    def test_check_flags_old_launcher_entry(self):
        p = self._write(
            {"hooks": {"Stop": [{"hooks": [_entry(f'{OLD_LAUNCHER}-I -S "{DIR_A}"')]}]}}
        )
        self.assertEqual(_run("--check", p).returncode, 1)

    def test_check_flags_bare_python_string(self):
        p = self._write(
            {"hooks": {"Stop": [{"hooks": [_entry(f'python -I -S "{DIR_A}"')]}]}}
        )
        r = _run("--check", p)
        self.assertEqual(r.returncode, 1)
        self.assertIn("bare python", r.stderr)

    def test_check_flags_non_bare_exec_command(self):
        for command in BAD_EXEC_COMMANDS:
            with self.subTest(command=command):
                entry = _exec_entry(DIR_A)
                entry["command"] = command
                p = self._write(
                    {"hooks": {"Stop": [{"hooks": [entry]}]}}, "exec.json"
                )
                r = _run("--check", p)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn(command, r.stderr)

    def test_check_flags_bad_exec_args(self):
        # command is python, but args are not -I [-S] plus one ${CLAUDE_PROJECT_DIR} hook path.
        for label, args in BAD_EXEC_ARGS.items():
            with self.subTest(case=label):
                entry = {"type": "command", "command": "python", "args": args}
                p = self._write({"hooks": {"Stop": [{"hooks": [entry]}]}}, "args.json")
                r = _run("--check", p)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertEqual(len(r.stderr.strip().splitlines()), 1, r.stderr)
                self.assertIn("args", r.stderr)

    def test_check_entry_rejects_bad_args_and_accepts_conforming(self):
        mod = _load_module()
        for label, args in BAD_EXEC_ARGS.items():
            with self.subTest(case=label):
                entry = {"type": "command", "command": "python", "args": args}
                self.assertIsNotNone(mod._check_entry(entry))
        for flags in (("-I", "-S"), ("-I",)):
            with self.subTest(flags=flags):
                self.assertIsNone(mod._check_entry(_exec_entry(DIR_A, flags)))

    def test_check_accepts_exec_form(self):
        p = self._write(
            {
                "hooks": {
                    "Stop": [
                        {
                            "hooks": [
                                _exec_entry(DIR_A),
                                _exec_entry(DIR_B, ("-I",)),
                            ]
                        }
                    ]
                }
            }
        )
        r = _run("--check", p)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_check_one_line_per_offending_entry(self):
        p = self._write(_fixture())
        r = _run("--check", p)
        self.assertEqual(r.returncode, 1)
        self.assertEqual(len(r.stderr.strip().splitlines()), 3, r.stderr)

    # usage

    def test_usage_errors_exit_2(self):
        self.assertEqual(_run(self.tmp / "missing.json").returncode, 2)
        bad = self.tmp / "bad.json"
        bad.write_text("{not json")
        self.assertEqual(_run(bad).returncode, 2)
        self.assertEqual(_run().returncode, 2)
        self.assertEqual(_run("--host", bad).returncode, 2)

    # real repository file

    def test_repo_settings_check_passes(self):
        r = _run("--check", REPO_SETTINGS)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_repo_settings_copy_is_a_fixed_point(self):
        p = self.tmp / "settings.json"
        shutil.copyfile(REPO_SETTINGS, p)
        r = _run(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("rewritten: 0", r.stdout)
        self.assertEqual(p.read_bytes(), REPO_SETTINGS.read_bytes())

    # --host

    @unittest.skipUnless(
        shutil.which("python"),
        "this host has no `python` command on PATH (only python3); "
        "the host check cannot succeed here",
    )
    def test_host_ok_when_python_spawns(self):
        r = _run("--host")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("host ok: python", r.stdout)

    def test_host_fails_with_no_python_on_path(self):
        # In process: shutil.which finds nothing, so no interpreter is looked up or spawned.
        mod = _load_module()
        err = io.StringIO()
        with mock.patch.object(mod.shutil, "which", return_value=None), \
                mock.patch.object(mod.subprocess, "run") as run, redirect_stderr(err):
            rc = mod._host()
        self.assertEqual(rc, 1)
        self.assertIn("host check failed: no `python` on PATH", err.getvalue())
        run.assert_not_called()

    def test_host_isolated_spawn_uses_path_python_with_isolation_flags(self):
        mod = _load_module()
        resolved = str(self.tmp / "bin" / "python")
        done = subprocess.CompletedProcess([resolved], 0, "", "")
        out = io.StringIO()
        with mock.patch.dict(mod.os.environ, {"PATH": "PATHVALUE"}), \
                mock.patch.object(mod.shutil, "which", return_value=resolved) as which, \
                mock.patch.object(mod.subprocess, "run", return_value=done) as run, \
                redirect_stdout(out):
            rc = mod._host()
        self.assertEqual(rc, 0)
        which.assert_called_once_with("python", path="PATHVALUE")
        self.assertEqual(run.call_args.args[0], [resolved, "-I", "-S", "-c", "pass"])
        self.assertNotIn("shell", run.call_args.kwargs)
        self.assertIn("host ok: python", out.getvalue())

    def test_host_isolated_spawn_reports_non_zero_exit(self):
        mod = _load_module()
        resolved = str(self.tmp / "bin" / "python")
        done = subprocess.CompletedProcess([resolved], 3, "", "boom")
        err = io.StringIO()
        with mock.patch.object(mod.shutil, "which", return_value=resolved), \
                mock.patch.object(mod.subprocess, "run", return_value=done), \
                redirect_stderr(err):
            rc = mod._host()
        self.assertEqual(rc, 1)
        self.assertIn("exited 3: boom", err.getvalue())

    # --check: shapes that do not start on both platforms

    def test_check_flags_exec_command_other_than_python(self):
        for command, args in (("sh", ["-c", "x"]), ("python3", ["-I", "x.py"])):
            with self.subTest(command=command):
                entry = {"type": "command", "command": command, "args": args}
                p = self._write({"hooks": {"Stop": [{"hooks": [entry]}]}}, "exec.json")
                r = _run("--check", p)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn(command, r.stderr)

    def test_check_flags_every_string_command(self):
        for command in ("bash x.sh", "python3 -I -S x.py"):
            with self.subTest(command=command):
                p = self._write({"hooks": {"Stop": [{"hooks": [_entry(command)]}]}}, "str.json")
                r = _run("--check", p)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn(command, r.stderr)


if __name__ == "__main__":
    unittest.main()
