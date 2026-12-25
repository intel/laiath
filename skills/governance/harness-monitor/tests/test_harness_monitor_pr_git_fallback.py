# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP-MON-LOC2: on the final render only, collect.pr_section falls back to `git diff <merge-base origin/main|main HEAD> HEAD`
(then meta.base_commit) when no resolve.diff exists; the live render leaves `pr` null.
Names start `test_pr_git_fallback_`. The temp repo lives under <checkout>/.laiath/tmp/run/."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import pr_lines  # noqa: E402

ROOT = HERE.parents[3]
GIT = ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', '-c', 'commit.gpgsign=false']


def _git(repo, *args):
    return subprocess.run([*GIT, '-C', str(repo), *args], capture_output=True, check=True).stdout.decode()


def _repo(with_base=True, with_main=True):
    """base B on `main`, commit M on main, feature branch merges M and adds src/ + tests/ files."""
    run = ROOT / '.laiath' / 'tmp' / 'run'
    run.mkdir(parents=True, exist_ok=True)
    repo = Path(tempfile.mkdtemp(prefix='prgit_', dir=run))
    _git(repo, 'init', '-q', '-b', 'main')
    (repo / 'old.txt').write_text('keep\ngone\n', encoding='utf-8')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', 'base')
    base = _git(repo, 'rev-parse', 'HEAD').strip()
    _git(repo, 'checkout', '-q', '-b', 'feat')
    (repo / 'old.txt').write_text('keep\n', encoding='utf-8')
    (repo / 'src').mkdir()
    (repo / 'src' / 'm.py').write_text('# a comment\nx = 1\n\ny = 2\n', encoding='utf-8')
    (repo / 'tests').mkdir()
    (repo / 'tests' / 'test_m.py').write_text('def test_m():\n    assert 1\n', encoding='utf-8')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', 'work')
    _git(repo, 'checkout', '-q', 'main')
    (repo / 'mainwork.py').write_text('a = 1\nb = 2\nc = 3\n', encoding='utf-8')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', 'M on main')
    _git(repo, 'checkout', '-q', 'feat')
    _git(repo, 'merge', '-q', '--no-edit', 'main')
    (repo / 'src' / 'n.py').write_text('z = 9\n', encoding='utf-8')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', 'more work')
    if not with_main:
        _git(repo, 'branch', '-q', '-m', 'main', 'trunk')
    td = repo / '.laiath' / 'tasks' / 'ep-s1'
    td.mkdir(parents=True)
    meta = {'base_commit': base} if with_base else {}
    (td / 'task.json').write_text(json.dumps({'parent': None, 'meta': meta}), encoding='utf-8')
    return repo, td, base


def _ctx(td, final=True):
    return SimpleNamespace(layout={}, task_dir=td, final=final)


def test_pr_git_fallback_counts_match():
    repo, td, base = _repo()
    mb = _git(repo, 'merge-base', 'main', 'HEAD').strip()
    assert mb != base
    pr = collect.pr_section(_ctx(td))
    diff = subprocess.run(['git', '-C', str(repo), 'diff', '--binary', mb, 'HEAD'], capture_output=True, check=True).stdout
    exp = pr_lines.count(diff, pr_lines.load_rules())
    assert pr is not None and pr['state'] == 'ok'
    assert pr['source'] == f"git:merge-base(main)={mb[:8]}..{pr['head'][:8]}"
    assert pr['base'] == mb
    for k, v in exp.items():
        assert pr[k] == v, (k, pr, exp)
    assert pr['files'] == 4  # old.txt, src/m.py, src/n.py, tests/test_m.py; mainwork.py (merged from main) excluded
    assert pr['total'] > 0 and pr['tests'] > 0 and pr['comments'] > 0 and pr['blank'] > 0 and pr['deleted'] == 1
    assert pr['net'] == pr['total'] - pr['deleted']


def test_pr_git_fallback_live_mode_is_none():
    _repo_, td, _base = _repo()
    assert collect.pr_section(_ctx(td, final=False)) is None


def test_pr_git_fallback_no_merge_base_uses_base_commit():
    repo, td, base = _repo(with_main=False)  # no main / origin/main branch to merge-base against
    pr = collect.pr_section(_ctx(td))
    assert pr is not None and pr['base'] == base
    assert pr['source'] == f"git:base_commit={base[:8]}..{pr['head'][:8]}"


def test_pr_git_fallback_no_merge_base_no_base_commit_is_none():
    _repo_, td, _base = _repo(with_base=False, with_main=False)
    assert collect.pr_section(_ctx(td)) is None


def test_pr_git_fallback_bad_base_is_none():
    _repo_, td, _base = _repo(with_main=False)
    (td / 'task.json').write_text(json.dumps({'meta': {'base_commit': 'deadbeef' * 5}}), encoding='utf-8')
    assert collect.pr_section(_ctx(td)) is None
