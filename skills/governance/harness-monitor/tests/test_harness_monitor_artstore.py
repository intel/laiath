# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V03: server.write_artifact_history, the files/ store and git capture (plan.md A2 / A7; D5 D6 D7 D11 D13 D14 D26 D31).

Light: `subprocess.run` and `shutil.which` are patched, nothing spawns."""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HM = Path(__file__).resolve().parent.parent / 'scripts'
sys.path.insert(0, str(HM))
import server  # noqa: E402

NOW = 1_800_000_000.0
SHA_A, SHA_B, SHA_C, BASE = 'a' * 40, 'b' * 40, 'c' * 40, 'e' * 40
PIN = 'abc1234'
PATCH = 'From x\n---\n a | 3 +-\n\ndiff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1,2 @@\n-old\n+new\n+more\n-- \n2.4\n'


def _put(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode('utf-8') if isinstance(text, str) else text)


def _src(tmp, **kw):
    td = tmp / 'task'
    files = [dict(rel=r, abs=td / r, versioned=v, owner=o) for r, v, o in
             (('plan.md', True, 'plan'), ('validation-status.json', False, 'smoke')) if (td / r).is_file()]
    src = dict(task_dir=td, task='task', files=files, repo=None, gitdir=None, head=None, base_sha=None, pin=None,
               tool_t=0.0, main_tx=None)
    src.update(kw)
    return src


def _gitsrc(tmp, **kw):
    gd = tmp / 'repo' / '.git'
    gd.mkdir(parents=True, exist_ok=True)
    return _src(tmp, **{**dict(repo=tmp / 'repo', gitdir=gd, head=SHA_B, base_sha=BASE), **kw})


class FakeGit:
    """Stand-in for subprocess.run: answers log / format-patch / diff and records every call."""

    def __init__(self, commits=((SHA_A, 'subj a'), (SHA_B, 'subj b')), fail=None):
        self.calls, self.commits, self.fail = [], list(commits), fail

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        sub = argv[argv.index('--work-tree') + 2:]
        if self.fail and self.fail in sub[0]:
            return SimpleNamespace(returncode=1, stdout=b'')
        if sub[0] == 'log':
            txt = ''.join(f'\x1e{s}\x1f100\x1f{subj}\n' for s, subj in self.commits)
        elif sub[0] == 'format-patch':
            txt = PATCH
        elif sub[:2] == ['diff', 'HEAD']:
            txt = 'diff --git a/w b/w\n--- a/w\n+++ b/w\n+w1\n'
        else:
            txt = 'diff --git a/b b/b\n--- a/b\n+++ b/b\n-x\n+y\n+z\n+q\n'
        return SimpleNamespace(returncode=0, stdout=txt.encode('utf-8'))

    def subs(self, name):
        return [c for c in self.calls if c[0][c[0].index('--work-tree') + 2] == name]


def _git(monkeypatch, fake=None, which='/usr/bin/git'):
    fake = fake or FakeGit()
    monkeypatch.setattr(server.subprocess, 'run', fake)
    monkeypatch.setattr(server.shutil, 'which', lambda name: which)
    return fake


def _disk_total(files_dir):
    return sum(p.stat().st_size for p in files_dir.rglob('*') if p.is_file() and p.name != 'index.json')


def test_version_capture_r1_r3(tmp_path, monkeypatch):
    _git(monkeypatch)
    out, memo = tmp_path / 'out', {}
    plan, vs = tmp_path / 'task' / 'plan.md', tmp_path / 'task' / 'validation-status.json'
    texts = ['one', 'two!', 'three!!']
    for t in texts:
        _put(plan, t)
        _put(vs, 'vs-' + t)
        idx = server.write_artifact_history(out, _src(tmp_path), memo, now=NOW)
    vers = idx['files']['plan.md']['versions']
    assert [v['rev'] for v in vers] == [1, 2, 3]
    for v, t in zip(vers, texts):
        assert (out / 'files' / v['stored']).read_bytes() == t.encode()
        assert v['sha256'] == hashlib.sha256(t.encode()).hexdigest()
        assert v['stored'] == f"task/plan.md/r{v['rev']}"
    st = plan.stat()
    os.utime(plan, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    idx = server.write_artifact_history(out, _src(tmp_path), memo, now=NOW + 1)
    assert [v['rev'] for v in idx['files']['plan.md']['versions']] == [1, 2, 3]
    assert not (out / 'files' / 'task' / 'plan.md' / 'r4').exists()
    ent = idx['files']['validation-status.json']
    assert len(ent['versions']) == 1 and ent['versions'][0]['rev'] == 3
    assert ent['versions'][0]['stored'] == 'task/validation-status.json/latest'
    assert (out / 'files' / 'task' / 'validation-status.json' / 'latest').read_bytes() == b'vs-three!!'
    assert idx['bytes'] == _disk_total(out / 'files')
    assert json.loads((out / 'files' / 'index.json').read_text(encoding='utf-8'))['schema'] == 'harness-monitor-files/v1'


def test_off_mode_counts_no_contents(tmp_path, monkeypatch):
    _git(monkeypatch)
    out, memo = tmp_path / 'out', {}
    plan = tmp_path / 'task' / 'plan.md'
    for t in ('one', 'two!'):
        _put(plan, t)
        idx = server.write_artifact_history(out, _src(tmp_path), memo, history='off', now=NOW)
    vers = idx['files']['plan.md']['versions']
    assert idx['history'] == 'off' and [v['rev'] for v in vers] == [1, 2]
    assert all(v['stored'] is None for v in vers)
    assert vers[1]['sha256'] == hashlib.sha256(b'two!').hexdigest() and vers[1]['size'] == 4
    assert not (out / 'files' / 'task').exists()
    assert idx['bytes'] == 0


def test_capped_keeps_earlier(tmp_path, monkeypatch):
    fake = _git(monkeypatch)
    out, memo = tmp_path / 'out', {}
    plan = tmp_path / 'task' / 'plan.md'
    cap = 100 / 2 ** 20
    _put(plan, 'a' * 60)
    idx = server.write_artifact_history(out, _src(tmp_path), memo, cap_mb=cap, now=NOW)
    assert idx['history'] == 'on'
    _put(plan, 'b' * 61)
    idx = server.write_artifact_history(out, _src(tmp_path), memo, cap_mb=cap, now=NOW)
    vers = idx['files']['plan.md']['versions']
    assert idx['history'] == 'capped'
    assert vers[0]['stored'] == 'task/plan.md/r1' and (out / 'files' / 'task' / 'plan.md' / 'r1').is_file()
    assert vers[1]['rev'] == 2 and vers[1]['stored'] is None and vers[1]['size'] == 61
    _put(plan, 'c')
    idx = server.write_artifact_history(out, _src(tmp_path), memo, cap_mb=cap, now=NOW)
    assert idx['history'] == 'capped' and idx['files']['plan.md']['versions'][2]['stored'] is None
    idx = server.write_artifact_history(out, _gitsrc(tmp_path), memo, cap_mb=cap, now=NOW)
    assert len(idx['git']['commits']) == 2
    for c in idx['git']['commits']:
        assert c['stored'] is None and (c['added'], c['deleted']) == (2, 1)
    assert idx['git']['build'] == dict(added=3, deleted=1, stored=None)
    assert fake.subs('format-patch')
    assert idx['bytes'] == _disk_total(out / 'files') == 60


def test_idle_poll_no_hash_no_spawn(tmp_path, monkeypatch):
    fake = _git(monkeypatch)
    out, memo = tmp_path / 'out', {}
    _put(tmp_path / 'task' / 'plan.md', 'one')
    _put(tmp_path / 'task' / 'validation-status.json', '{}')
    src = _gitsrc(tmp_path)
    src['files'] = _src(tmp_path)['files']
    server.write_artifact_history(out, src, memo, now=NOW)
    first_calls = len(fake.calls)
    assert first_calls > 0
    n = dict(sha=0, read=0, write=0)
    real_sha, real_rb, real_rt, real_aw = hashlib.sha256, Path.read_bytes, Path.read_text, server._atomic_write

    def sha(*a, **k):
        n['sha'] += 1
        return real_sha(*a, **k)

    def rb(self, *a, **k):
        n['read'] += 1
        return real_rb(self, *a, **k)

    def rt(self, *a, **k):
        n['read'] += 1
        return real_rt(self, *a, **k)

    def aw(*a, **k):
        n['write'] += 1
        return real_aw(*a, **k)

    monkeypatch.setattr(server, 'hashlib', SimpleNamespace(sha256=sha))
    monkeypatch.setattr(Path, 'read_bytes', rb)
    monkeypatch.setattr(Path, 'read_text', rt)
    monkeypatch.setattr(server, '_atomic_write', aw)
    monkeypatch.setattr(server.subprocess, 'Popen', lambda *a, **k: (_ for _ in ()).throw(AssertionError('spawn')))
    idx = server.write_artifact_history(out, src, memo, now=NOW + 60)
    assert n == dict(sha=0, read=0, write=0)
    assert len(fake.calls) == first_calls
    assert idx['git']['head_seen'] == SHA_B


def test_git_rows_from_stub(tmp_path, monkeypatch):
    fake = _git(monkeypatch)
    out, memo = tmp_path / 'out', {}
    files = out / 'files'
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, pin=PIN), memo, now=NOW)
    g = idx['git']
    assert g['available'] is True and g['head_seen'] == SHA_B and g['base_sha'] == BASE
    assert [(c['sha'], c['subject'], c['time'], c['added'], c['deleted']) for c in g['commits']] == [
        (SHA_A, 'subj a', 100.0, 2, 1), (SHA_B, 'subj b', 100.0, 2, 1)]
    for c in g['commits']:
        assert c['stored'] == f"commits/{c['sha']}.patch" and (files / c['stored']).read_text() == PATCH
    assert g['build'] == dict(added=3, deleted=1, stored='build.diff') and (files / 'build.diff').is_file()
    assert g['worktree'] == dict(added=1, deleted=0, stored='worktree.diff') and (files / 'worktree.diff').is_file()
    assert g['pin'] == dict(sha=PIN, stored=f'pin/{PIN}.patch') and (files / 'pin' / f'{PIN}.patch').read_text() == PATCH
    log = fake.subs('log')[0][0]
    assert log[-3:] == ['--reverse', '--format=%x1e%H%x1f%ct%x1f%s', f'{BASE}..{SHA_B}']
    assert len(fake.subs('format-patch')) == 3
    assert idx['bytes'] == _disk_total(files)
    fake.commits.append((SHA_C, 'subj c'))
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, pin=PIN, head=SHA_C), memo, now=NOW + 60)
    patched = [c[0][-1] for c in fake.subs('format-patch')]
    assert patched == [SHA_A, SHA_B, PIN, SHA_C]
    assert [c['sha'] for c in idx['git']['commits']] == [SHA_A, SHA_B, SHA_C]
    assert idx['git']['head_seen'] == SHA_C and idx['bytes'] == _disk_total(files)


def test_git_env_optional_locks(tmp_path, monkeypatch):
    fake = _git(monkeypatch)
    src = _gitsrc(tmp_path, pin=PIN)
    server.write_artifact_history(tmp_path / 'out', src, {}, now=NOW)
    assert {c[0][c[0].index('--work-tree') + 2] for c in fake.calls} == {'log', 'format-patch', 'diff'}
    for argv, kw in fake.calls:
        assert argv[:7] == ['git', '-c', 'safe.directory=*', '--git-dir', str(src['gitdir']), '--work-tree',
                            str(src['repo'])]
        assert kw['env']['GIT_OPTIONAL_LOCKS'] == '0'
        assert kw['timeout'] == 30 and kw['capture_output'] is True


def test_no_git_no_error(tmp_path, monkeypatch):
    fake = _git(monkeypatch, which=None)
    idx = server.write_artifact_history(tmp_path / 'out', _gitsrc(tmp_path, pin=PIN), {}, now=NOW)
    assert idx['git']['available'] is False and idx['git']['commits'] == []
    assert idx['git']['worktree'] is None and idx['git']['pin'] is None and idx['git']['build'] is None
    _git(monkeypatch, fake)
    idx = server.write_artifact_history(tmp_path / 'out2', _src(tmp_path), {}, now=NOW)
    assert idx['git']['available'] is False and idx['git']['commits'] == []
    for kw in (dict(gitdir=None), dict(head=None), dict(base_sha=None)):
        idx = server.write_artifact_history(tmp_path / 'out3', _gitsrc(tmp_path, **kw), {}, now=NOW)
        assert idx['git']['available'] is False and idx['git']['commits'] == []
    assert fake.calls == []


def _stored_patches(out):
    return sorted(p.name for p in (out / 'files' / 'commits').glob('*.patch')) if (out / 'files' / 'commits').is_dir() else []


def test_git_failure_keeps_rows(tmp_path, monkeypatch):
    fake = _git(monkeypatch)
    out, memo = tmp_path / 'out', {}
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, tool_t=1.0), memo, now=NOW)
    files = out / 'files'
    assert [c['sha'] for c in idx['git']['commits']] == [SHA_A, SHA_B] and idx['git']['worktree']
    fake.commits.append((SHA_C, 'subj c'))
    fake.fail = 'diff'
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, head=SHA_C, tool_t=1.0), memo, now=NOW)
    g = idx['git']
    assert [c['sha'] for c in g['commits']] == [SHA_A, SHA_B] and g['head_seen'] == SHA_B and g['available'] is True
    assert _stored_patches(out) == [f'{SHA_A}.patch', f'{SHA_B}.patch']
    assert (files / 'build.diff').is_file() and (files / 'worktree.diff').is_file()
    assert not (files / 'commits' / f'{SHA_C}.patch').exists()
    assert idx['bytes'] == _disk_total(files)
    assert memo['git_fail']['cmd'] == 'diff'
    n = len(fake.calls)
    server.write_artifact_history(out, _gitsrc(tmp_path, head=SHA_C, tool_t=1.0), memo, now=NOW)
    assert len(fake.calls) == n
    fake.fail = None
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, head=SHA_C, tool_t=2.0), memo, now=NOW)
    g = idx['git']
    assert [c['sha'] for c in g['commits']] == [SHA_A, SHA_B, SHA_C] and g['head_seen'] == SHA_C
    assert 'git_fail' not in memo and idx['bytes'] == _disk_total(files)
    n = len(fake.calls)
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, head=None, tool_t=3.0), memo, now=NOW)
    assert len(fake.calls) == n and [c['sha'] for c in idx['git']['commits']] == [SHA_A, SHA_B, SHA_C]
    assert _stored_patches(out) == [f'{s}.patch' for s in (SHA_A, SHA_B, SHA_C)]
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, gitdir=None), memo, now=NOW)
    assert idx['git']['commits'] == [] and idx['git']['available'] is False
    assert _stored_patches(out) == [] and idx['bytes'] == _disk_total(files)


def test_git_failure_capped_keeps_patches(tmp_path, monkeypatch):
    fake = _git(monkeypatch)
    out, memo = tmp_path / 'out', {}
    plan = tmp_path / 'task' / 'plan.md'
    _put(plan, 'one')
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, tool_t=1.0), memo, now=NOW)
    cap = (idx['bytes'] + 10) / 2 ** 20
    _put(plan, 'x' * 50)
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, tool_t=1.0), memo, cap_mb=cap, now=NOW)
    assert idx['history'] == 'capped'
    pre = _stored_patches(out)
    assert pre == [f'{SHA_A}.patch', f'{SHA_B}.patch']
    fake.commits.append((SHA_C, 'subj c'))
    fake.fail = 'diff'
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, head=SHA_C, tool_t=2.0), memo, cap_mb=cap, now=NOW)
    g = idx['git']
    assert idx['history'] == 'capped' and _stored_patches(out) == pre
    assert [c['sha'] for c in g['commits']] == [SHA_A, SHA_B] and all(c['stored'] for c in g['commits'])
    assert g['head_seen'] == SHA_B and idx['bytes'] == _disk_total(out / 'files')
    fake.fail = None
    idx = server.write_artifact_history(out, _gitsrc(tmp_path, head=SHA_C, tool_t=3.0), memo, cap_mb=cap, now=NOW)
    assert _stored_patches(out) == pre and idx['git']['commits'][2]['stored'] is None
    assert idx['bytes'] == _disk_total(out / 'files')


def _task_src(tmp, name, rels):
    td = tmp / name
    owners = {'plan.md': ('plan', True), 'validation-status.json': ('smoke', False)}
    files = [dict(rel=r, abs=td / r, versioned=owners[r][1], owner=owners[r][0]) for r in rels if (td / r).is_file()]
    return _src(tmp, task_dir=td, task=name, files=files)


def test_task_rebinding_resets_files(tmp_path, monkeypatch):
    _git(monkeypatch)
    out, memo = tmp_path / 'out', {}
    a = tmp_path / 'taskA'
    for t in ('a1', 'a22', 'a333'):
        _put(a / 'plan.md', t)
        _put(a / 'validation-status.json', 'vs-' + t)
        idx = server.write_artifact_history(out, _task_src(tmp_path, 'taskA', ('plan.md', 'validation-status.json')),
                                            memo, now=NOW)
    assert idx['task'] == 'taskA' and [v['rev'] for v in idx['files']['plan.md']['versions']] == [1, 2, 3]
    _put(tmp_path / 'taskB' / 'plan.md', 'b-one')
    idx = server.write_artifact_history(out, _task_src(tmp_path, 'taskB', ('plan.md',)), memo, now=NOW + 1)
    assert idx['task'] == 'taskB' and set(idx['files']) == {'plan.md'}
    vers = idx['files']['plan.md']['versions']
    assert [v['rev'] for v in vers] == [1] and vers[0]['sha256'] == hashlib.sha256(b'b-one').hexdigest()
    task_dir = out / 'files' / 'task'
    assert sorted(p.relative_to(task_dir).as_posix() for p in task_dir.rglob('*') if p.is_file()) == ['plan.md/r1']
    assert (task_dir / 'plan.md' / 'r1').read_bytes() == b'b-one'
    assert idx['bytes'] == _disk_total(out / 'files')
    assert json.loads((out / 'files' / 'index.json').read_text(encoding='utf-8'))['task'] == 'taskB'


def test_store_without_task_binds_without_reset(tmp_path, monkeypatch):
    _git(monkeypatch)
    out, memo = tmp_path / 'out', {}
    _put(tmp_path / 'taskA' / 'plan.md', 'a1')
    server.write_artifact_history(out, _task_src(tmp_path, 'taskA', ('plan.md',)), memo, now=NOW)
    memo['index'].pop('task')  # a store written before the `task` key existed
    _put(tmp_path / 'taskA' / 'plan.md', 'a22')
    idx = server.write_artifact_history(out, _task_src(tmp_path, 'taskA', ('plan.md',)), memo, now=NOW + 1)
    assert idx['task'] == 'taskA' and [v['rev'] for v in idx['files']['plan.md']['versions']] == [1, 2]


def test_index_memo_rebuilt(tmp_path, monkeypatch):
    fake = _git(monkeypatch)
    out = tmp_path / 'out'
    _put(tmp_path / 'task' / 'plan.md', 'one')
    src = _gitsrc(tmp_path)
    src['files'] = _src(tmp_path)['files']
    first = server.write_artifact_history(out, src, {}, now=NOW)
    body = (out / 'files' / 'index.json').read_bytes()
    calls = len(fake.calls)
    memo = {}
    again = server.write_artifact_history(out, src, memo, now=NOW + 60)
    assert [v['rev'] for v in again['files']['plan.md']['versions']] == [1]
    assert again == json.loads(json.dumps(first)) and memo['index'] is again
    assert (out / 'files' / 'index.json').read_bytes() == body
    assert len(fake.calls) == calls
