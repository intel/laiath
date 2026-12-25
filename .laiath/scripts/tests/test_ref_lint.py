# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ref_lint: task-local ids in durable text (docs/harness/self-contained-references.md)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ref_lint  # noqa: E402


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=cwd, check=True,
                   capture_output=True)


def _repo(tmp_path, files):
    _git(tmp_path, "init", "-q", "-b", "main")
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "checkout", "-q", "-b", "feat")
    return str(tmp_path)


def _commit(root, rel, text, msg="change"):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", msg)


def test_new_hit_in_diff_fails(tmp_path):
    root = _repo(tmp_path, {"a.py": "x = 1\n"})
    _commit(root, "a.py", "x = 1\n# per d-foo-bar and HG-112\n")
    terms = {t for _p, _n, t in ref_lint.check_diff("main", root, baseline={})}
    assert terms == {"d-foo-bar", "HG-112"}


def test_unchanged_baseline_file_passes_and_growth_fails(tmp_path):
    root = _repo(tmp_path, {"a.py": "# old WP3\n"})
    _commit(root, "a.py", "# old WP3\nnew = 1\n")
    assert ref_lint.check_diff("main", root, baseline={"a.py": 1}) == []
    _commit(root, "a.py", "# old WP3\n# new FIX2\n")
    assert [t for _p, _n, t in ref_lint.check_diff("main", root, baseline={"a.py": 1})] == ["FIX2"]


def test_file_absent_from_baseline_with_hit_fails(tmp_path):
    root = _repo(tmp_path, {"a.py": "x = 1\n"})
    _commit(root, "b.py", "# DA-4\n")
    assert len(ref_lint.check_diff("main", root, baseline={"a.py": 5})) == 1


def test_heading_defined_design_decision_is_exempt():
    text = "## D1 Choice\nSee D1 and D2.\n"
    assert [t for _p, _n, t in ref_lint.scan_text("docs/x.md", text)] == ["D2"]


def test_resolvable_references_never_hit():
    text = "S-12 RC3 #338 abc1234 see skill S-591 and issue #1\n"
    assert ref_lint.scan_text("docs/x.md", text) == []


def test_task_dir_and_fixture_are_exempt():
    text = "d-foo-bar HG-1 WP2\n"
    assert ref_lint.scan_text(".laiath/tasks/t/prd.md", text) == []
    assert ref_lint.scan_text(".claude/hooks/tests/fixtures/x.txt", text) == []
    assert ref_lint.scan_text("docs/x.md", text) != []


def test_guarded_rules_fire_only_with_their_guard():
    assert ref_lint.scan_text("a.md", "I8 is fine\nt101 is fine\nc7 is fine\n") == []
    terms = [t for _p, _n, t in ref_lint.scan_text("a.md", "entry I8\nsubtask t101\nclaim c7\n")]
    assert terms == ["I8", "t101", "c7"]


def test_log_and_text_modes(tmp_path):
    root = _repo(tmp_path, {"a.py": "x = 1\n"})
    _commit(root, "a.py", "x = 2\n", msg="Fix leak\n\nDecided in D10")
    assert [t for _p, _n, t in ref_lint.log_hits("main", root)] == ["D10"]
    f = tmp_path / "body.md"
    f.write_text("Plain words, no ids.\n", encoding="utf-8")
    assert ref_lint.main(["text", "--file", str(f)]) == 0
    f.write_text("Because of d-foo-bar.\n", encoding="utf-8")
    assert ref_lint.main(["text", "--file", str(f)]) == 1


def test_usage_error_exits_2():
    assert ref_lint.main([]) == 2
    assert ref_lint.main(["baseline"]) == 2


def test_log_skips_commits_already_on_remote_branch(tmp_path):
    root = _repo(tmp_path, {"a.py": "x = 1\n"})
    _commit(root, "a.py", "x = 2\n", msg="old commit per d-foo-bar D10")
    assert len(ref_lint.log_hits("main", root)) == 2
    # the branch was pushed: origin/feat points at the old commit
    _git(root, "update-ref", "refs/remotes/origin/feat", "HEAD")
    assert ref_lint.log_hits("main", root) == []
    _commit(root, "a.py", "x = 3\n", msg="new commit per WP9")
    assert [t for _p, _n, t in ref_lint.log_hits("main", root)] == ["WP9"]
