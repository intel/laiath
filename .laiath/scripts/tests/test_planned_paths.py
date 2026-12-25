# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""planned_paths.py classifier tests on a temporary git repo (plan D4, WP5)."""
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / ".laiath" / "scripts" / "planned_paths.py"
SNIPPET_REVS = ("a48adac62",)
NEWDIR = ".laiath/scripts/tests/fixtures/pr_impact/"


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def snippet_source():
    for rev in SNIPPET_REVS:
        r = subprocess.run(["git", "show", f"{rev}:.claude/agents/check.md"], cwd=REPO, capture_output=True)
        if r.returncode == 0 and r.stdout:
            m = re.search(r"Classify each path with this snippet.*?```python\n(.*?)```",
                          r.stdout.decode("utf-8"), re.S)
            if m:
                return textwrap.dedent(m.group(1))
    return None


class Repo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        git(self.root, "init", "-q", "-b", "main")
        git(self.root, "config", "user.email", "t@t")
        git(self.root, "config", "user.name", "t")
        self.write(".laiath/scripts/tests/fixtures/x.txt", "x")
        self.write(".laiath/scripts/existing/old.py", "o")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-qm", "base")
        self.base = git(self.root, "rev-parse", "HEAD")
        self.task = self.root / ".laiath" / "tasks" / "t"
        (self.task / "wp").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, content="y"):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)

    def plan(self, files, scope_lines=""):
        brief = ".laiath/tasks/t/wp/WP1.md"
        self.write(brief, "# WP1\n\n## Files\n" + "".join(f"- `{f}`\n" for f in files) + "\n## ULT\nnone\n")
        (self.task / "plan.md").write_text("WP1 plan\n" + scope_lines, encoding="utf-8")
        (self.task / "subtasks.json").write_text(json.dumps(
            {"items": {"t1": {"kind": "implement", "status": "completed", "brief": brief}}}))

    def run_cli(self):
        env = {k: v for k, v in os.environ.items() if k != "LAIATH_SUBTASKS_FILE"}  # the ledger is the task file
        r = subprocess.run([sys.executable, "-I", str(SCRIPT), str(self.task), self.base], cwd=self.root,
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return {ln for ln in r.stdout.splitlines() if not ln.split()[1].startswith(".laiath/tasks/")}

    def run_snippet(self):
        src = snippet_source()
        if src is None:
            self.skipTest("base check.md snippet unreachable (shallow clone)")
        f = self.root.parent / (self.root.name + "_snip.py")
        f.write_text(src)
        try:
            r = subprocess.run([sys.executable, "-I", str(f), str(self.task), self.base], cwd=self.root,
                               capture_output=True, text=True)
        finally:
            f.unlink()
        self.assertEqual(r.returncode, 0, r.stderr)
        return {ln for ln in r.stdout.splitlines() if not ln.split()[1].startswith(".laiath/tasks/")}

    def new_files(self):
        for n in ("a.json", "b.json", "c.py"):
            self.write(NEWDIR + n)


class Tests(Repo):
    def test_new_dir_entry_covers_children(self):
        self.new_files()
        self.plan([NEWDIR])
        want = {f"PLANNED {NEWDIR}{n} WP1" for n in ("a.json", "b.json", "c.py")}
        self.assertEqual(self.run_cli(), want)
        # negative control: the base snippet leaves them UNPLANNED
        self.assertEqual(self.run_snippet(), {f"UNPLANNED {NEWDIR}{n}" for n in ("a.json", "b.json", "c.py")})

    def test_existing_dir_entry_needs_child_name(self):
        d = ".laiath/scripts/existing/"
        self.write(d + "new1.py")
        self.write(d + "new2.py")
        self.plan([d, d + "new1.py"])
        out = self.run_cli()
        self.assertIn(f"PLANNED {d}new1.py WP1", out)
        self.assertIn(f"UNPLANNED {d}new2.py", out)

    def test_sibling_outside_dir_unplanned(self):
        self.new_files()
        self.write(".laiath/scripts/tests/fixtures/other/z.json")
        self.plan([NEWDIR])
        out = self.run_cli()
        self.assertIn("UNPLANNED .laiath/scripts/tests/fixtures/other/z.json", out)
        self.assertIn(f"PLANNED {NEWDIR}a.json WP1", out)

    def test_protected_root_entry_rejected(self):
        self.write(".claude/newdir/a.py")
        self.write(".harness/newdir/b.py")
        self.write(".laiath/scripts/newdir/c.py")
        for entry in (".claude/", ".laiath/scripts/", ".harness/", ".laiath/", "./", ".", "/",
                      ".laiath/scripts/../scripts/", ".laiath/scripts/new*/"):
            self.plan([entry])
            out = self.run_cli()
            self.assertFalse([ln for ln in out if ln.startswith("PLANNED")], (entry, out))
            self.assertEqual(len([ln for ln in out if ln.startswith("UNPLANNED")]), 3, (entry, out))

    def test_guard_path_stays_guard(self):
        self.write(".laiath/scripts/validation_status.py")
        self.plan([".laiath/scripts/validation_status.py", ".laiath/scripts/"])
        self.assertIn("GUARD .laiath/scripts/validation_status.py", self.run_cli())

    def test_conftest_under_dir_entry_unplanned(self):
        self.new_files()
        for n in ("conftest.py", "__init__.py", "sitecustomize.py", "usercustomize.py", "evil.pth"):
            self.write(NEWDIR + n)
        self.plan([NEWDIR])
        out = self.run_cli()
        for n in ("conftest.py", "__init__.py", "sitecustomize.py", "usercustomize.py", "evil.pth"):
            self.assertIn(f"UNPLANNED {NEWDIR}{n}", out)
        self.assertIn(f"PLANNED {NEWDIR}a.json WP1", out)
        # an explicit token still plans it
        self.plan([NEWDIR, NEWDIR + "conftest.py"])
        self.assertIn(f"PLANNED {NEWDIR}conftest.py WP1", self.run_cli())

    def test_hook_names_case_insensitive(self):
        self.new_files()
        names = ("Conftest.py", "__INIT__.py", "x.PTH")
        for n in names:
            self.write(NEWDIR + n)
        self.write(NEWDIR + "data.json")
        self.plan([NEWDIR])
        out = self.run_cli()
        self.assertIn(f"PLANNED {NEWDIR}data.json WP1", out)
        for n in names:
            self.assertIn(f"UNPLANNED {NEWDIR}{n}", out)

    def test_scope_additions_rule_unchanged(self):
        self.write(".claude/hooks/new_hook_helper.py")
        self.plan([], "Scope additions: WP1: `.claude/hooks/new_hook_helper.py`\n")
        self.assertIn("PLANNED .claude/hooks/new_hook_helper.py WP1", self.run_cli())

    def test_snippet_parity(self):
        self.write(".claude/agents/a.md")
        self.write(".laiath/scripts/existing/n.py")
        self.write(".laiath/scripts/validation_lint.py")
        self.write("laiath/Cargo.toml")
        self.write("laiath/src/ignored.rs")
        self.write(".laiath/scripts/tests/fixtures/q.txt")
        d = ".laiath/scripts/tests/fixtures/"
        self.plan([".claude/agents/a.md:10-20", ".laiath/scripts/existing/", d, d + "q.txt",
                   ".laiath/scripts/validation_lint.py"])
        self.assertEqual(self.run_cli(), self.run_snippet())

    def test_subtasks_env_ledger_wins(self):
        # HG-003: $LAIATH_SUBTASKS_FILE is the WP ledger when set (as validation_status._wp_pending)
        self.new_files()
        self.plan([NEWDIR])
        led = self.ledger({"t1": {"kind": "implement", "status": "completed", "brief": ".laiath/tasks/t/wp/WP1.md"}})
        (self.task / "subtasks.json").write_text(json.dumps({"items": {}}))
        self.assertEqual(self.run_cli(), {f"UNPLANNED {NEWDIR}{n}" for n in ("a.json", "b.json", "c.py")})
        r = self.run_env(led)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.out_of(r), {f"PLANNED {NEWDIR}{n} WP1" for n in ("a.json", "b.json", "c.py")})

    def test_env_ledger_foreign_task_brief_ignored(self):
        # the env ledger is shared by tasks: another task's completed wp/WP1.md must not plan this task's paths
        self.new_files()
        self.plan([NEWDIR])
        led = self.ledger({"t1": {"kind": "implement", "status": "completed",
                                  "brief": ".laiath/tasks/other/wp/WP1.md"}})
        r = self.run_env(led)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.out_of(r), {f"UNPLANNED {NEWDIR}{n}" for n in ("a.json", "b.json", "c.py")})

    def test_env_ledger_missing_is_empty_with_marker(self):
        self.new_files()
        self.plan([NEWDIR])  # the task file would plan them; no fallback when the env path is set
        missing = Path(self.aux.name) / "nope.json"
        r = self.run_env(missing)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("WP-LEDGER-MISSING", r.stderr)
        self.assertEqual(self.out_of(r), {f"UNPLANNED {NEWDIR}{n}" for n in ("a.json", "b.json", "c.py")})

    def test_default_ledger_missing_is_empty_with_marker(self):
        # HG-006 (1): no $LAIATH_SUBTASKS_FILE and no <task>/subtasks.json -> empty ledger + marker, no crash
        self.new_files()
        self.write(".claude/hooks/new_hook_helper.py")
        self.plan([NEWDIR], "Scope additions: FIX9: `.claude/hooks/new_hook_helper.py`\n")
        (self.task / "subtasks.json").unlink()
        env = {k: v for k, v in os.environ.items() if k != "LAIATH_SUBTASKS_FILE"}
        r = subprocess.run([sys.executable, "-I", str(SCRIPT), str(self.task), self.base], cwd=self.root,
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("WP-LEDGER-MISSING", r.stderr)
        out = self.out_of(r)
        self.assertIn("PLANNED .claude/hooks/new_hook_helper.py FIX9", out)
        self.assertIn(f"UNPLANNED {NEWDIR}a.json", out)

    def test_task_dir_in_other_checkout_reads_brief_from_task(self):
        # HG-006 (2): cwd is a worktree without the task dir; briefs resolve against the task dir, not cwd
        self.new_files()
        task = Path(self.aux.name) / "main" / ".laiath" / "tasks" / "t"
        (task / "wp").mkdir(parents=True)
        brief = ".laiath/tasks/t/wp/WP1.md"
        (task / "wp" / "WP1.md").write_text(f"# WP1\n\n## Files\n- `{NEWDIR}`\n\n## ULT\nnone\n", encoding="utf-8")
        (task / "plan.md").write_text("WP1 plan\n", encoding="utf-8")
        led = self.ledger({"t1": {"kind": "implement", "status": "completed", "brief": brief}})
        self.assertFalse((self.root / brief).exists())
        env = dict(os.environ, LAIATH_SUBTASKS_FILE=str(led))
        r = subprocess.run([sys.executable, "-I", str(SCRIPT), str(task), self.base], cwd=self.root,
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.out_of(r), {f"PLANNED {NEWDIR}{n} WP1" for n in ("a.json", "b.json", "c.py")})

    def test_brief_file_missing_is_skipped_with_marker(self):
        self.new_files()
        self.plan([NEWDIR])
        (self.task / "wp" / "WP1.md").unlink()
        r = self.run_env(self.ledger({"t1": {"kind": "implement", "status": "completed",
                                             "brief": ".laiath/tasks/t/wp/WP1.md"}}))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("WP-BRIEF-MISSING", r.stderr)
        self.assertEqual(self.out_of(r), {f"UNPLANNED {NEWDIR}{n}" for n in ("a.json", "b.json", "c.py")})

    @property
    def aux(self):
        if not hasattr(self, "_aux"):
            self._aux = tempfile.TemporaryDirectory()
            self.addCleanup(self._aux.cleanup)
        return self._aux

    def ledger(self, items):
        led = Path(self.aux.name) / "ledger.json"
        led.write_text(json.dumps({"items": items}))
        return led

    def run_env(self, led):
        env = dict(os.environ, LAIATH_SUBTASKS_FILE=str(led))
        return subprocess.run([sys.executable, "-I", str(SCRIPT), str(self.task), self.base], cwd=self.root,
                              capture_output=True, text=True, env=env)

    @staticmethod
    def out_of(r):
        return {ln for ln in r.stdout.splitlines() if not ln.split()[1].startswith(".laiath/tasks/")}


if __name__ == "__main__":
    unittest.main()
