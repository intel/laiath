#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the shell-write feed of V4 and S3b (design v2 section 7.5, K34; amends K27 and K31).

The conservative Bash-write parser lives in `_option_pipeline.py` (`bash_writes`), `bash_touched` turns Bash tool calls
into project-relative files, `analyze_stop` and `read_subagents` feed them to the existing V4 file set and the S3b tool
counter, and the offline audit imports the same parser. Covered here: the parser forms, the filters (hook-owned paths,
`__pycache__`, `/dev/*`, paths outside the project, dynamic targets), the caps, structured `touched()` staying
structured-only, V4 firing on main and subagent shell writes (including the saved phase-3 `sa-on2` shape: heredoc,
python `open`, `sed -i` by a subagent), the kill switch, no new block class, S3b counting write-bearing subagent Bash,
fail-open on pathological input, and agreement between the library and the audit parser.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_bash_writes.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_bash_writes.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, LIB, REPO_ROOT, TB, HookRunner, load, write_transcript  # noqa: E402

BASE = "/work/proj"


def bash_entry(cmd, i=0, cwd=BASE, tid=None):
    e = TB._entry("assistant", [{"type": "tool_use", "id": tid or "b%d" % i, "name": "Bash", "input": {"command": cmd}}], 100 + i)
    if cwd is not None:
        e["cwd"] = cwd
    return e


class Parser(unittest.TestCase):
    def w(self, cmd, cwd=BASE):
        paths, dyn, hints, r2 = LIB.bash_writes(cmd, cwd)
        return {p: f for p, f in paths}, dyn, hints, r2

    def test_forms(self):
        p, _d, _h, _r = self.w("cat > kvstore/store.py <<'EOF'\nx = 1 > 0\nopen('evil.txt','w')\nEOF\npython3 -m unittest 2>&1 | tail -3")
        self.assertEqual(p, {BASE + "/kvstore/store.py": ">"})
        p, _d, _h, _r = self.w("echo a >> docs/log.md; echo b | tee -a out/x.txt other.txt; ls 2>/dev/null; cmd >/dev/null 2>&1")
        self.assertEqual(sorted(p), [BASE + "/docs/log.md", BASE + "/other.txt", BASE + "/out/x.txt"])
        p, _d, _h, _r = self.w("sed -i 's/a/b/' src/one.py src/two.py; sed -i.bak -e 's/x/y/' three.txt; sed -n '1,5p' read_only.txt")
        self.assertEqual(sorted(p), [BASE + "/src/one.py", BASE + "/src/two.py", BASE + "/three.txt"])
        p, _d, _h, _r = self.w("cp a.txt b.txt; mv old.py new.py; git mv x.md docs/x.md")
        self.assertEqual(sorted(x[len(BASE) + 1:] for x in p), ["b.txt", "docs/x.md", "new.py", "old.py", "x.md"])

    def test_quoted_operator_dynamic_targets_and_cd(self):
        self.assertEqual(self.w("grep '>' file.txt; echo \"a > b\"; python3 -c 'print(1 > 0)'")[0], {})
        p, dyn, _h, _r = self.w("cd sub/dir && echo x > f.txt; echo y > $OUT; echo z > ~/home.txt; echo w > *.log")
        self.assertEqual(p, {BASE + "/sub/dir/f.txt": ">"})
        self.assertEqual(dyn, 3)

    def test_python_open_literal_and_variable(self):
        cmd = "python3 - <<'EOF'\np='kvstore/cli.py'\nt=open(p).read()\nopen(p,'w').write(t)\np='tests/test_x.py'\nopen(p,'w').write('x')\nEOF"
        p, _d, h, _r = self.w(cmd)
        self.assertEqual(sorted(x[len(BASE) + 1:] for x in p), ["kvstore/cli.py", "tests/test_x.py"])
        self.assertEqual(h, [])

    def test_never_raises_on_garbage(self):
        for cmd in ("echo 'unterminated > f", "\x00\xff <<<< >>>> ((", "", "sed -i", "cp", "tee", ">", "cat <<EOF\nnever closed > f"):
            paths, _dyn, _hints, _r2 = LIB.bash_writes(cmd, BASE)
            self.assertIsInstance(paths, list)

    def test_audit_uses_the_library_parser(self):
        audit = load("option_pipeline_audit_bw", os.path.join(REPO_ROOT, ".laiath", "scripts", "option_pipeline_audit.py"))
        audit.load_lib(HOOKS_DIR)
        for cmd in ("cat > a/b.py <<'EOF'\nx\nEOF", "sed -i 's/a/b/' f.txt", "cp x y; mv p q", "echo hi > $OUT",
                    "python3 -c \"open(sys.argv[1],'w').write('x')\"", "git push origin main", ""):
            self.assertEqual(audit.bash_writes(cmd, BASE), LIB.bash_writes(cmd, BASE), cmd)


class BashTouched(unittest.TestCase):
    def test_relative_to_base_and_cwd(self):
        ents = [bash_entry("cat > kvstore/store.py <<'EOF'\nx\nEOF", 0),
                bash_entry("cd tests && echo t > test_a.py", 1),
                bash_entry("echo x > " + BASE + "/README.md", 2),
                bash_entry("echo y > f.txt", 3, cwd=BASE + "/sub")]
        self.assertEqual(LIB.bash_touched(ents, BASE), ["README.md", "kvstore/store.py", "sub/f.txt", "tests/test_a.py"])

    def test_filters(self):
        ents = [bash_entry("echo a > /tmp/scratch.txt; echo b > /dev/null; echo c > $OUT; echo d > ~/x", 0),
                bash_entry("echo e > .laiath/.option-pipeline/records/x.json", 1),
                bash_entry("echo f > kvstore/__pycache__/m.pyc", 2),
                bash_entry("echo g > .git/HEAD; echo h > .pytest_cache/v", 3),
                bash_entry("python3 -m unittest discover -s tests 2>&1 | tail -5; ls; cat kvstore/store.py", 4)]
        self.assertEqual(LIB.bash_touched(ents, BASE), [])

    def test_windows_and_git_bash_spellings_of_the_base(self):
        wb = "C:/work/proj"
        ents = [bash_entry("echo x > a/b.py", 0, cwd="C:\\work\\proj"),
                bash_entry("echo y > /c/work/proj/c/d.py", 1, cwd="C:\\work\\proj"),
                bash_entry("echo z > C:/work/proj/e.py", 2, cwd="C:\\work\\proj"),
                bash_entry("echo n > /c/elsewhere/f.py", 3, cwd="C:\\work\\proj")]
        self.assertEqual(LIB.bash_touched(ents, wb), ["a/b.py", "c/d.py", "e.py"])

    def test_only_assistant_bash_tool_use_counts(self):
        user = TB._entry("user", [{"type": "tool_result", "tool_use_id": "b0", "content": "echo x > a/b.py"}], 1)
        text = TB._entry("assistant", [{"type": "text", "text": "I ran echo x > a/b.py"}], 2)
        edit = TB._entry("assistant", [{"type": "tool_use", "id": "e", "name": "Edit", "input": {"file_path": "z/y.py"}}], 3)
        self.assertEqual(LIB.bash_touched([user, text, edit], BASE), [])

    def test_caps_and_fail_open(self):
        big = "echo x > kvstore/a.py; " + ("echo y > pad.txt; " * 100000)
        self.assertIn("kvstore/a.py", LIB.bash_touched([bash_entry(big, 0)], BASE))
        many = [bash_entry("echo x > d%d/f.py" % i, i) for i in range(LIB.BASH_CMDS_MAX + 50)]
        self.assertLessEqual(len(LIB.bash_touched(many, BASE)), LIB.BASH_CMDS_MAX)
        weird = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": 5}}]}},
                 {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": None}]}},
                 {"type": "assistant", "message": "text"}, {"type": "assistant"}, {}]
        self.assertEqual(LIB.bash_touched(weird, BASE), [])

    def test_kill_switch(self):
        ents = [bash_entry("echo x > a/b.py", 0)]
        old = LIB.BASH_WRITES_ENABLED
        try:
            LIB.BASH_WRITES_ENABLED = False
            self.assertEqual(LIB.bash_touched(ents, BASE), [])
        finally:
            LIB.BASH_WRITES_ENABLED = old
        self.assertEqual(LIB.bash_touched(ents, BASE), ["a/b.py"])

    def test_structured_touched_is_unchanged(self):
        ents = [bash_entry("echo x > a/b.py", 0)]
        self.assertEqual(LIB.touched(ents, BASE), ([], []))


class AnalyzeStop(unittest.TestCase):
    def _an(self, main_entries, sub=None, text=None):
        text = text or ("Done." + TB._fence(TB._t0_block(1, "Add per-key expiry to the store package")))
        entries = [TB._entry("user", "go", 0)] + main_entries + [TB._entry("assistant", [{"type": "text", "text": text}], 900)]
        return LIB.analyze_stop(text, entries, None, "/nonexistent-root", "sess-x", BASE, sub=sub)

    def test_main_shell_writes_make_a_t0_block_v4_and_are_named(self):
        an = self._an([bash_entry("cat > kvstore/store.py <<'EOF'\nx\nEOF", 1), bash_entry("echo t > tests/test_a.py", 2)])
        v4 = [v for v in an["violations"] if v["code"] == "V4"]
        self.assertEqual(len(v4), 1)
        self.assertIn("2 top-level directories", v4[0]["errors"][0])
        self.assertIn("2 of them written through shell commands", v4[0]["errors"][0])
        self.assertIn("bash_files:2", an["features"])

    def test_single_directory_shell_writes_stay_t0(self):
        an = self._an([bash_entry("cat > kvstore/store.py <<'EOF'\nx\nEOF", 1), bash_entry("sed -i 's/a/b/' kvstore/cli.py README.md", 2)])
        self.assertEqual([v["code"] for v in an["violations"]], [])
        self.assertIn("bash_files:3", an["features"])

    def test_shell_and_structured_files_union_without_double_count(self):
        edit = TB._entry("assistant", [{"type": "tool_use", "id": "e", "name": "Edit", "input": {"file_path": BASE + "/kvstore/store.py"}}], 1)
        an = self._an([edit, bash_entry("echo x > kvstore/store.py", 2), bash_entry("echo x > kvstore/cli.py", 3)])
        self.assertEqual([v["code"] for v in an["violations"]], [])
        self.assertIn("bash_files:1", an["features"])           # only cli.py is shell-only

    def test_more_than_five_files_via_shell_is_v4(self):
        cmds = [bash_entry("echo x > pkg/f%d.py" % i, i + 1) for i in range(6)]
        an = self._an(cmds)
        self.assertEqual([v["code"] for v in an["violations"]], ["V4"])
        self.assertIn("6 files in 1 top-level directories", an["violations"][0]["errors"][0])

    def test_tier_above_floor_is_not_flagged(self):
        t1 = TB._t1_block(1, "Add per-key expiry to the store package")
        an = self._an([bash_entry("echo x > a/f.py; echo y > b/g.py", 1)], text="Done." + TB._fence(t1))
        self.assertNotIn("V4", [v["code"] for v in an["violations"]])

    def test_window_is_per_block(self):
        first = "Package one." + TB._fence(TB._t0_block(1, "Package one choice"))
        second = "Package two." + TB._fence(TB._t0_block(2, "Package two choice"))
        entries = [TB._entry("user", "go", 0), bash_entry("echo x > a/f.py; echo y > b/g.py", 1),
                   TB._entry("assistant", [{"type": "text", "text": first}], 2),
                   bash_entry("echo z > b/h.py", 3)]
        an = LIB.analyze_stop(second, entries + [TB._entry("assistant", [{"type": "text", "text": second}], 4)], None,
                              "/nonexistent-root", "sess-x", BASE)
        v4 = [v for v in an["violations"] if v["code"] == "V4"]
        self.assertEqual(len(v4), 1)                            # package one is charged, the small package two is not
        self.assertIn("2 top-level directories", v4[0]["errors"][0])

    def test_kill_switch_removes_the_feed(self):
        old = LIB.BASH_WRITES_ENABLED
        try:
            LIB.BASH_WRITES_ENABLED = False
            an = self._an([bash_entry("echo x > a/f.py; echo y > b/g.py", 1)])
            self.assertEqual(an["violations"], [])
        finally:
            LIB.BASH_WRITES_ENABLED = old


class HookRepro(unittest.TestCase):
    """The saved phase-3 `sa-on2-1` and `sa-on3-2` shape through the real hook: a subagent writes with Bash only."""

    SID = "sess-bashw"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.base)

    def sub_entries(self):
        cmds = ["cat > kvstore/store.py <<'EOF'\nclass Store: pass\nEOF",
                "python3 - <<'EOF'\np='kvstore/cli.py'\nt=open(p).read()\nopen(p,'w').write(t+'x')\np='tests/test_store.py'\nopen(p,'w').write('t')\nEOF",
                "sed -i 's/old/new/' README.md",
                "python3 -m unittest discover -s tests 2>&1 | tail -3"]
        ents = [bash_entry(c, i, cwd=self.base, tid="s%d" % i) for i, c in enumerate(cmds)]
        ents.append(TB._entry("assistant", [{"type": "tool_use", "id": "hb", "name": "SubagentHandback", "input": {"message": "done"}}], 50))
        return ents

    def main_entries(self, text):
        tr = [TB._entry("user", "Implement the change and decide engineering choices yourself.", 0),
              TB._entry("assistant", [{"type": "tool_use", "id": "toolu_ag", "name": "Agent",
                                       "input": {"subagent_type": "implement", "prompt": "do it"}}], 1),
              TB._entry("user", [{"type": "tool_result", "tool_use_id": "toolu_ag",
                                  "content": [{"type": "text", "text": "Async agent launched successfully."}]}], 2),
              TB._entry("assistant", [{"type": "text", "text": text}], 3)]
        return tr

    def stop(self, text, subs=True, active=False, headless=True):
        path = os.path.join(self.base, self.SID + ".jsonl")
        write_transcript(path, self.main_entries(text))
        if subs:
            sdir = os.path.join(self.base, self.SID, "subagents")
            os.makedirs(sdir, exist_ok=True)
            write_transcript(os.path.join(sdir, "agent-a1.jsonl"), self.sub_entries())
        payload = {"hook_event_name": "Stop", "session_id": self.SID, "transcript_path": path, "stop_hook_active": active,
                   "last_assistant_message": text, "background_tasks": []}
        return self.hr.run(payload, headless)

    def events(self, **match):
        evs = self.hr.events()
        for e in evs:
            self.assertEqual(LIB.check_event(e), [], e)
        return [e for e in evs if all(e.get(k) == v for k, v in match.items())]

    def test_subagent_shell_writes_make_a_t0_block_v4(self):
        text = "Done." + TB._fence(TB._t0_block(1, "Add per-key expiry to the store package"))
        rc, out, _err = self.stop(text)
        self.assertEqual(rc, 0)
        self.assertEqual(out["decision"], "block")
        self.assertIn("Stop check V4", out["reason"])
        self.assertIn("2 top-level directories", out["reason"])
        self.assertIn("written through shell commands", out["reason"])
        e = self.events(stage="S3")[0]
        self.assertEqual((e["action"], e["outcome"], e["tier"]), ("block", "V4", "T0"))
        self.assertTrue(any(f.startswith("bash_files:") for f in e["matched_features"]), e["matched_features"])
        st = self.hr.state(self.SID)
        self.assertEqual(st["scope"]["tool_use_total"], 1 + 3)    # Agent + 3 write-bearing subagent Bash calls; the test run is not a write

    def test_the_block_releases_after_one_hold_and_no_new_block_class(self):
        text = "Done." + TB._fence(TB._t0_block(1, "Add per-key expiry to the store package"))
        self.assertEqual(self.stop(text)[1]["decision"], "block")
        rc, out, _e = self.stop(text, active=True)
        self.assertEqual((rc, out), (0, None))
        codes = {e["stage"] for e in self.events()}
        self.assertTrue(codes <= {"S3", "S4", "S5", "S6", "S3b"}, codes)

    def test_t1_with_record_passes(self):
        from _testkit_option_pipeline import valid_record, write_record
        b = TB._t1_block(1, "Add per-key expiry to the store package")
        write_record(self.hr.root, valid_record(b["pipeline_ref"], self.SID, "T1", chosen=b.get("chosen")))
        rc, out, _e = self.stop("Done." + TB._fence(b))
        self.assertEqual((rc, out), (0, None))

    def test_interactive_is_an_event_not_a_block(self):
        text = "Done." + TB._fence(TB._t0_block(1, "Add per-key expiry to the store package"))
        rc, out, _e = self.stop(text, headless=False)
        self.assertEqual(rc, 0)
        self.assertNotIn("decision", out or {})
        self.assertEqual(self.events(stage="S3")[0]["action"], "allow")

    def test_s3b_counts_subagent_write_commands(self):
        # no decision block at all: 1 Agent dispatch + 4 subagent write commands reaches TOOL_MIN (5)
        cmds = ["echo x > pkg/f%d.py" % i for i in range(4)]
        ents = [bash_entry(c, i, cwd=self.base, tid="s%d" % i) for i, c in enumerate(cmds)]
        path = os.path.join(self.base, self.SID + ".jsonl")
        text = "All implemented."
        write_transcript(path, self.main_entries(text))
        sdir = os.path.join(self.base, self.SID, "subagents")
        os.makedirs(sdir, exist_ok=True)
        write_transcript(os.path.join(sdir, "agent-a1.jsonl"), ents)
        payload = {"hook_event_name": "Stop", "session_id": self.SID, "transcript_path": path, "stop_hook_active": False,
                   "last_assistant_message": text, "background_tasks": []}
        rc, out, _e = self.hr.run(payload, True)
        self.assertEqual(out["decision"], "block")
        self.assertIn("Stop check S3b", out["reason"])

    def test_read_only_subagent_bash_does_not_count(self):
        ents = [bash_entry("ls; cat README.md; python3 -m unittest 2>&1 | tail -3", i, cwd=self.base, tid="s%d" % i) for i in range(6)]
        path = os.path.join(self.base, self.SID + ".jsonl")
        text = "All implemented."
        write_transcript(path, self.main_entries(text))
        sdir = os.path.join(self.base, self.SID, "subagents")
        os.makedirs(sdir, exist_ok=True)
        write_transcript(os.path.join(sdir, "agent-a1.jsonl"), ents)
        payload = {"hook_event_name": "Stop", "session_id": self.SID, "transcript_path": path, "stop_hook_active": False,
                   "last_assistant_message": text, "background_tasks": []}
        rc, out, _e = self.hr.run(payload, True)
        self.assertEqual((rc, out), (0, None))
        self.assertEqual(self.hr.state(self.SID)["scope"]["tool_use_total"], 1)


if __name__ == "__main__":
    unittest.main()
