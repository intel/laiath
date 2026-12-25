# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP42a: pending.valid / valid_why (D50': A tree match by validation_status._valid_pending, B fix-verify/regression step)."""
import importlib.util
import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

import harness_sim as hs
from test_harness_monitor_sim import snaps  # noqa: F401  (module fixture)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE))
import collect  # noqa: E402

REPO = HERE.parents[3]
VS_SRC = REPO / '.laiath' / 'scripts' / 'validation_status.py'
NOW = 1_800_000_000.0
T_REC = '2026-10-15T00:00:09+00:00'
T_OLD = '2026-10-15T00:00:01+00:00'
T_NEW = '2026-10-15T00:05:00+00:00'

TESTSET = """deps:
  - src
cases:
  - id: C01
    title: one
    tier: smoke
  - id: C02
    title: two
    tier: full
"""

NEEDS_CHROME = pytest.mark.skipif(not hs.CHROME.exists(), reason='Chrome not installed')
pytestmark = pytest.mark.skipif(not VS_SRC.is_file() or shutil.which('git') is None, reason='needs git + validation_status.py')


def _git(repo, *a):
    subprocess.run(['git', '-C', str(repo), *a], check=True, capture_output=True)


def _vs(repo):
    spec = importlib.util.spec_from_file_location('_vpies_vs', repo / '.laiath' / 'scripts' / 'validation_status.py')
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(repo / '.laiath' / 'scripts'))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(repo / '.laiath' / 'scripts'))
    return mod


@pytest.fixture
def env(tmp_path):
    collect._VALID_CACHE.clear()
    repo = tmp_path / 'repo'
    (repo / '.laiath' / 'scripts').mkdir(parents=True)
    shutil.copytree(VS_SRC.parent, repo / '.laiath' / 'scripts', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.log'))
    (repo / 'src').mkdir()
    (repo / 'src' / 'a.txt').write_text('one\n', encoding='utf-8')
    td = repo / '.laiath' / 'tasks' / 't1'
    td.mkdir(parents=True)
    (td / 'validation-testset.yaml').write_text(TESTSET, encoding='utf-8')
    _git(repo, 'init', '-q')
    _git(repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'add', '-A')
    _git(repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'init')
    return repo, td


def _ctx(repo, td, flow_nodes=(), with_flow=True):
    ctx = collect.Ctx(args=Namespace(laiath=repo), layout={}, run=Namespace(agents={}), task_dir=td, now=NOW,
                      path_map=[], mode='local')
    if with_flow:
        ctx.cache['flow'] = dict(flow=dict(nodes=list(flow_nodes)), counters={})
    return ctx


def _tree(repo, td):
    vs = _vs(repo)
    return vs._snapshot(repo, vs._all_specs(vs._load_testset(td)))


def _write(td, name, recs):
    (td / name).write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')


def _rec(repo, td, ts=T_REC, **kw):
    return dict(case='C01', outcome='PASS', timestamp=ts, tree=_tree(repo, td), **kw)


def _p(repo, td, **kw):
    collect._VALID_CACHE.clear()
    return collect.validation_rows(_ctx(repo, td, **kw))['pending']


FIX = [dict(id='dbg_fix_verify', state='idle', current=True)]


def test_a_valid_in_fix_verify(env):
    repo, td = env
    _write(td, 'validation-pending.jsonl', [_rec(repo, td)])
    p = _p(repo, td, flow_nodes=FIX)
    assert p['valid'] is True and p['valid_why'] == ''


def test_b_edited_case_path_invalid(env):
    repo, td = env
    _write(td, 'validation-pending.jsonl', [_rec(repo, td)])
    (repo / 'src' / 'a.txt').write_text('changed\n', encoding='utf-8')
    p = _p(repo, td, flow_nodes=FIX)
    assert p['valid'] is False and p['valid_why'] == 'uncommitted records do not match the working tree'


def test_b2_check_never_writes_the_repo_object_store(env):
    """A sidecar mounts the repo read-only: the tree check must not write blob/tree objects into it."""
    repo, td = env
    _write(td, 'validation-pending.jsonl', [_rec(repo, td)])
    (repo / 'src' / 'a.txt').write_text('changed again\n', encoding='utf-8')  # snapshot needs a new blob + tree
    (repo / 'src' / 'b.txt').write_text('new\n', encoding='utf-8')
    before = sorted(p.name for p in (repo / '.git' / 'objects').rglob('*') if p.is_file())
    p = _p(repo, td, flow_nodes=FIX)
    assert p['valid'] is False and p['valid_why'] == 'uncommitted records do not match the working tree'
    assert sorted(p.name for p in (repo / '.git' / 'objects').rglob('*') if p.is_file()) == before
    assert str(repo / '.laiath' / 'scripts') not in sys.path


def test_c_no_records_no_task_and_section_failure(env, monkeypatch):
    repo, td = env
    p = _p(repo, td, flow_nodes=FIX)  # no pending file
    assert p['valid'] is False and p['valid_why'] == 'no uncommitted run records'
    _write(td, 'validation-pending.jsonl', [_rec(repo, td, at_base=True)])
    p = _p(repo, td, flow_nodes=FIX)
    assert p['valid'] is False and p['valid_why'] == 'no uncommitted run records'
    (td / 'validation-pending.jsonl').unlink()
    (td / 'validation-status.verify.json').write_text(json.dumps(dict(generated_at=T_REC, taxonomy={'a': {'b': [
        dict(id='C01', state='fresh', last_outcome='PASS')]}})), encoding='utf-8')
    p = _p(repo, td, flow_nodes=FIX)
    assert p['valid'] is False and p['valid_why'] == 'no uncommitted run records'
    ctx = _ctx(repo, td)
    ctx.task_dir = None
    p = collect.validation_rows(ctx)['pending']
    assert p['valid'] is False and p['valid_why'] == 'no task bound'

    def boom(c):
        raise RuntimeError('x')
    monkeypatch.setattr(collect, 'SECTIONS', [('validation', boom)])
    snap = collect.build_snapshot(_ctx(repo, td))
    assert snap['validation']['pending']['valid'] is False
    assert snap['validation']['pending']['valid_why'] == 'validation section failed'


def test_d_step_condition(env):
    repo, td = env
    _write(td, 'validation-pending.jsonl', [_rec(repo, td, ts=T_REC)])
    idle = [dict(id='dbg_fix_verify', state='idle', current=False)]
    _write(td, 'validation-pending-history.jsonl', [dict(case='C02', promoted_at=T_NEW)])
    p = _p(repo, td, flow_nodes=idle)
    assert p['valid'] is False and p['valid_why'] == 'not in a fix-verify or regression step'
    running = [dict(id='dbg_rerun_stale', state='running', current=False)]
    assert _p(repo, td, flow_nodes=running)['valid'] is True
    # no flow cache: the history clause alone decides
    p = _p(repo, td, with_flow=False)
    assert p['valid'] is False and p['valid_why'] == 'not in a fix-verify or regression step'
    _write(td, 'validation-pending-history.jsonl', [dict(case='C02', promoted_at=T_OLD)])
    assert _p(repo, td, with_flow=False)['valid'] is True
    assert _p(repo, td, flow_nodes=idle)['valid'] is True
    (td / 'validation-pending-history.jsonl').unlink()
    assert _p(repo, td, flow_nodes=idle)['valid'] is True


def test_e_cannot_check(env, monkeypatch):
    repo, td = env
    _write(td, 'validation-pending.jsonl', [_rec(repo, td)])
    (repo / '.laiath' / 'scripts' / 'validation_status.py').unlink()
    p = _p(repo, td, flow_nodes=FIX)
    assert p['valid'] is False and p['valid_why'].startswith('cannot check the working tree:')
    shutil.copy(VS_SRC, repo / '.laiath' / 'scripts' / 'validation_status.py')
    src = (repo / '.laiath' / 'scripts' / 'validation_status.py')
    src.write_text(src.read_text(encoding='utf-8') + '\n\ndef _valid_pending(*a, **k):\n    raise RuntimeError("boom")\n',
                   encoding='utf-8')
    p = _p(repo, td, flow_nodes=FIX)
    assert p['valid'] is False and p['valid_why'].startswith('cannot check the working tree:')


# ---- WP42b: DOM rows (pies above "Validation - committed") ----
def _probe(snaps, tmp_path, edit=None, name='S4'):
    snaps(name)
    s = json.loads(Path(snaps.cache[name + '_path']).read_text(encoding='utf-8'))
    if edit:
        edit(s['validation'] if 'validation' in s else s)
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / 'v.json'
    p.write_text(json.dumps(s), encoding='utf-8')
    d = hs.dom_probe(p, tmp_path / 'probe')
    assert d is not None and d['errors'] == []
    return d


def _counts(title):
    return {k: int(n) for k, n in (x.rsplit(' ', 1) for x in title.split(', '))}


@NEEDS_CHROME
def test_dom_a_s4_pies(snaps, tmp_path):
    def e(v):
        v['pending']['valid'] = True
        v['pending']['valid_why'] = ''
    d = _probe(snaps, tmp_path, e)
    n = len(snaps('S4')['validation']['committed']['rows'])
    c, u = d['pies']['committed'], d['pies']['uncommitted']
    assert n > 0 and sum(_counts(c['title']).values()) == n
    assert not u['grey'] and c['caption'].startswith('committed: ') and u['caption'].startswith('uncommitted: ')
    for x in (c, u):
        assert ' of ' in x['caption'] and ' cases pass' in x['caption']
    assert d['pies']['prev'].startswith('H2:Validation - committed')


@NEEDS_CHROME
def test_dom_b_s1_grey(snaps, tmp_path):
    def e(v):
        v['pending']['valid'] = False
        v['pending']['valid_why'] = 'no uncommitted run records'
    d = _probe(snaps, tmp_path, e, 'S1')
    u = d['pies']['uncommitted']
    assert u['grey'] and u['disc'] == '#6b7079' and u['caption'] == 'uncommitted: not in use'
    assert u['title'] == 'uncommitted: not valid: no uncommitted run records'


@NEEDS_CHROME
def test_dom_c_fallback_and_no_validation(snaps, tmp_path):
    def e(v):
        v['pending'].pop('valid', None)
        v['pending'].pop('valid_why', None)
    d = _probe(snaps, tmp_path, e)
    assert not d['pies']['uncommitted']['grey']

    snaps('S4')
    s = json.loads(Path(snaps.cache['S4_path']).read_text(encoding='utf-8'))
    del s['validation']
    p = tmp_path / 'nov'
    p.mkdir()
    (p / 'v.json').write_text(json.dumps(s), encoding='utf-8')
    d = hs.dom_probe(p / 'v.json', p / 'probe')
    assert d is not None and d['errors'] == [] and not d['pies'].get('committed')


@NEEDS_CHROME
def test_dom_d_other_and_partial(snaps, tmp_path):
    def e(v):
        v['pending']['valid'] = True
        v['committed']['rows'][0]['status'] = 'queued'
    d = _probe(snaps, tmp_path, e)
    assert _counts(d['pies']['committed']['title'])['queued'] == 1

    def e2(v):
        v['pending']['valid'] = True
        rows = v['committed']['rows']
        i = next(i for i, r in enumerate(rows) if r['status'] == 'pass')
        rows[i]['passes'], rows[i]['passes_needed'] = 1, 2
    base = _probe(snaps, tmp_path / 'b', lambda v: v['pending'].__setitem__('valid', True))
    d = _probe(snaps, tmp_path / 'p', e2)
    t = _counts(d['pies']['committed']['title'])
    assert t['partial pass'] == 1

    def pn(c):
        return int(c.split(': ')[1].split(' of ')[0])
    assert pn(d['pies']['committed']['caption']) == pn(base['pies']['committed']['caption']) - 1


@NEEDS_CHROME
def test_dom_e_tables_unchanged(snaps, tmp_path):
    d = _probe(snaps, tmp_path / 'x', lambda v: v['pending'].__setitem__('valid', True))
    ref = _probe(snaps, tmp_path / 'y', lambda v: v['pending'].__setitem__('valid', True))
    # tables/legend never read the pies: identical with the pies block removed from the page
    snaps('S4')
    s = json.loads(Path(snaps.cache['S4_path']).read_text(encoding='utf-8'))
    p = tmp_path / 'z'
    p.mkdir()
    (p / 'v.json').write_text(json.dumps(s), encoding='utf-8')
    z = hs.dom_probe(p / 'v.json', p / 'probe', page_edit=lambda pg: pg.replace('renderPies(s.validation,s);', '', 1))
    for k in ('t-vc_text', 't-vp_text'):
        assert d['tables'][k] == z['tables'][k] == ref['tables'][k]
    assert d['vlegend'] == z['vlegend']


def _pn(c):
    return int(c.split(': ')[1].split(' of ')[0])


@NEEDS_CHROME
def test_dom_f_numbers_inside(snaps, tmp_path):
    d = _probe(snaps, tmp_path, lambda v: v['pending'].__setitem__('valid', True))
    for k in ('committed', 'uncommitted'):
        x = d['pies'][k]
        assert [n['cls'] for n in x['nums']] == ['p', 'f'] and x['svgW'] == '112'
        p, f = x['nums']
        assert int(p['text']) == _pn(x['caption']) and int(f['text']) == _counts(x['title']).get('fail', 0)
        assert p['inside'] and f['inside']
        assert p['fill'] == 'rgb(63, 174, 106)' and f['fill'] == 'rgb(224, 82, 77)'


@NEEDS_CHROME
def test_dom_g_fail_counts(snaps, tmp_path):
    base = _probe(snaps, tmp_path / 'b', lambda v: v['pending'].__setitem__('valid', True))

    def e(v):
        v['pending']['valid'] = True
        rows = v['committed']['rows']
        next(r for r in rows if r['status'] == 'pass')['status'] = 'fail'
    d = _probe(snaps, tmp_path / 'f', e)
    b, c = base['pies']['committed']['nums'], d['pies']['committed']['nums']
    assert int(c[1]['text']) == int(b[1]['text']) + 1 and int(c[0]['text']) == int(b[0]['text']) - 1
    assert c[1]['text'] == '1' or int(b[1]['text']) > 0


@NEEDS_CHROME
def test_dom_h_unused_uncommitted_grey(snaps, tmp_path):
    why = r'cannot check the working tree: RuntimeError: C:\tmp\shots\vud_sim\S19\laiath\.laiath\scripts\validation_status.py missing'

    def e(v):
        v['pending']['valid'] = False
        v['pending']['valid_why'] = why
    u = _probe(snaps, tmp_path, e)['pies']['uncommitted']
    assert u['grey'] and u['disc'] == '#6b7079' and u['nums'] == []
    assert u['caption'] == 'uncommitted: not in use'
    assert u['title'].startswith('uncommitted: not valid: cannot check the working tree: RuntimeError:')


@NEEDS_CHROME
def test_dom_i_no_committed_grey(snaps, tmp_path):
    def e(v):
        v['pending']['valid'] = True
        v['committed']['present'] = False
    c = _probe(snaps, tmp_path, e)['pies']['committed']
    assert c['grey'] and c['nums'] == [] and c['caption'] == 'committed: no committed status'
