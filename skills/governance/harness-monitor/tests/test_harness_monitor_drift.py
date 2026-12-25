# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Flow drift direction (stale / skew / undecided) from git blob history, on real git fixtures."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import flow_verify  # noqa: E402
from test_harness_monitor_binding import _build, _flow, _external_layout, _own_tree  # noqa: E402

LAIATH = HERE.parents[3]
pytestmark = pytest.mark.skipif(not shutil.which('git'), reason='git not on PATH')
CV = '.laiath/scripts/check_verdict.py'
DBG = '.claude/agents/debug.md'


def g(repo, *args):
    r = subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'core.autocrlf=false',
                        '-C', str(repo), *args], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def commit(repo, msg):
    g(repo, 'add', '-A')
    g(repo, 'commit', '-q', '-m', msg)


@pytest.fixture(autouse=True)
def _clear_cache():
    flow_verify._DIRECTION.clear()


@pytest.fixture
def flow():
    return _flow()


def _repo(tmp_path, flow, name='r', with_cv=True):
    """A git repo whose first commit holds the flow's workflow files; `flow` is synced to them."""
    r = tmp_path / name
    _own_tree(r, flow)
    if not with_cv:
        (r / CV).unlink()
    g(tmp_path, 'init', '-q', '-b', 'main', str(r))
    commit(r, 'base')
    return r


def _edit(repo, rel):
    with open(repo / rel, 'a', encoding='utf-8', newline='\n') as f:
        f.write('edited\n')


def test_git_blob_matches_hash_object(tmp_path):
    p = tmp_path / 'f'
    p.write_bytes(b'a\r\nb\x00c\n')
    assert flow_verify.git_blob(p.read_bytes()) == g(tmp_path, 'hash-object', str(p))


@pytest.mark.parametrize('commit_it', [True, False])
def test_same_tree_file_moved_on_is_stale(tmp_path, flow, commit_it):
    r = _repo(tmp_path, flow)
    _edit(r, DBG)
    if commit_it:
        commit(r, 'edit')
    a = flow_verify.assess(flow, r, r)
    assert (a['kind'], a['basis'], a['severity']) == ('stale', 'git', 'warn')


def test_older_tree_with_newer_flow_is_skew(tmp_path, flow):
    """The user's case: branch `new` adds check_verdict.py and edits debug.md and syncs flow.json; main stays older."""
    r = _repo(tmp_path, flow, with_cv=False)
    g(r, 'checkout', '-q', '-b', 'new')
    _own_tree(r, flow)  # adds check_verdict.py with its anchors
    _edit(r, DBG)
    flow_verify.write_hashes(flow, r)
    commit(r, 'new')
    g(r, 'checkout', '-q', 'main')
    assert not (r / CV).exists()
    a = flow_verify.assess(flow, r, r)
    assert (a['kind'], a['basis']) == ('skew', 'git') and 'fix_plan' in a['nodes']


def test_mixed_directions(tmp_path, flow):
    r = _repo(tmp_path, flow)
    _edit(r, 'CLAUDE.md')  # moved on after the sync: flow-behind
    commit(r, 'claude')
    # AGENTS.md: the flow was synced to a version this repo never had: tree-behind
    flow['source_blobs']['AGENTS.md'] = flow_verify.git_blob(b'never in this repo\n')
    _edit(r, 'AGENTS.md')
    a = flow_verify.assess(flow, r, r)
    assert (a['kind'], a['basis']) == ('undecided', 'mixed')


def test_worktree_own_in_sync_main_behind(tmp_path, flow):
    main = _repo(tmp_path, flow, with_cv=False)
    wt = tmp_path / 'wt'
    g(main, 'worktree', 'add', '-q', '-b', 'wtb', str(wt))
    _own_tree(wt, flow)  # adds check_verdict.py with its anchors
    _edit(wt, DBG)
    flow_verify.write_hashes(flow, wt)
    commit(wt, 'wt')
    assert flow_verify.verify(flow, wt) == []
    a = flow_verify.assess(flow, main, own=wt)
    assert (a['kind'], a['basis']) == ('skew', 'own-match') and 'fix_plan' in a['nodes']


def test_no_source_blobs_is_undecided(tmp_path, flow):
    r = _repo(tmp_path, flow)
    _edit(r, DBG)
    del flow['source_blobs']
    a = flow_verify.assess(flow, r, r)
    assert (a['kind'], a['basis']) == ('undecided', 'no-blobs')


def test_not_a_repo_is_no_git(tmp_path, flow):
    t = _own_tree(tmp_path / 'plain', flow)
    _edit(t, DBG)
    a = flow_verify.assess(flow, t, t)
    assert (a['kind'], a['basis']) == ('undecided', 'no-git')


def test_git_absent_is_no_git(tmp_path, flow, monkeypatch):
    r = _repo(tmp_path, flow)
    _edit(r, DBG)

    def boom(*a, **k):
        raise FileNotFoundError('git')
    monkeypatch.setattr(flow_verify.subprocess, 'run', boom)
    a = flow_verify.assess(flow, r, r)
    assert (a['kind'], a['basis']) == ('undecided', 'no-git')


def _shallow_clone(tmp_path, flow):
    """Depth-1 clone whose only commit has a newer debug.md than the one `flow` was synced to."""
    src = _repo(tmp_path, flow, 'src')
    _edit(src, DBG)
    commit(src, 'newer')
    dst = tmp_path / 'shallow'
    g(tmp_path, 'clone', '-q', '--depth', '1', src.as_uri(), str(dst))
    assert g(dst, 'rev-parse', '--is-shallow-repository') == 'true'
    return dst


def test_shallow_clone_is_undecided(tmp_path, flow):
    dst = _shallow_clone(tmp_path, flow)
    a = flow_verify.assess(flow, dst, dst)
    assert (a['kind'], a['basis']) == ('undecided', 'shallow')


def test_external_empty_monitor_tree_is_skew(tmp_path, flow):
    bare = tmp_path / 'bare'
    bare.mkdir()
    t = _own_tree(tmp_path / 't', flow)
    _edit(t, DBG)
    a = flow_verify.assess(flow, t, bare)
    assert (a['kind'], a['basis']) == ('skew', 'no-own-files')


def test_external_snapshot_never_stale(tmp_path, monkeypatch, flow):
    root = _build(tmp_path, local=False)
    hm = tmp_path / 'hm'
    hm.mkdir()
    (hm / 'flow.json').write_text(json.dumps(flow), encoding='utf-8')
    monkeypatch.setattr(collect, '_HERE', hm)
    monkeypatch.setattr(flow_verify, 'OWN', _shallow_clone(tmp_path, flow))
    shutil.rmtree(root / 'laiath' / '.claude', ignore_errors=True)
    snap = collect.build_snapshot(collect.load_ctx(_external_layout(root)))
    assert snap['flow']['drift_kind'] in ('skew', 'undecided') and snap['flow']['stale'] is False


@pytest.mark.skipif(not LAIATH.exists(), reason='LAIATH checkout absent')
def test_source_blobs_match_worktree_files():
    f = _flow()
    assert set(f['source_blobs']) == set(f['sources'])
    for rel, blob in f['source_blobs'].items():
        assert blob == flow_verify.git_blob(flow_verify._read(LAIATH, rel)), rel
        # an uncommitted source edit (fix-verify runs on the working tree before the commit) cannot equal HEAD yet;
        # once committed the file is clean and the HEAD check below applies
        if subprocess.run(['git', '-C', str(LAIATH), 'diff', '--quiet', 'HEAD', '--', rel]).returncode != 0:
            continue
        assert blob == subprocess.run(['git', '-C', str(LAIATH), 'rev-parse', f'HEAD:{rel}'], capture_output=True,
                                      text=True).stdout.strip(), rel  # the committed blob, so --find-object works
