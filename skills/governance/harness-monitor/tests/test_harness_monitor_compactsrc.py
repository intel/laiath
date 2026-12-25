# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Auto-compact window sources (plan.md 7.6, C-COMPACT): settings / env fallback in local mode only, source order,
invalid values skipped, `not configured (default)` vs `unknown` on the main ctx card.

Every test deletes CLAUDE_CODE_AUTO_COMPACT_WINDOW from the environment (autouse fixture) unless it sets it, and the
sim's --home / --laiath are tmp dirs: a developer's real settings never decide a result."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import collect  # noqa: E402
import harness_sim  # noqa: E402
import test_harness_monitor_ctxcard as cc  # noqa: E402

KEY = 'CLAUDE_CODE_AUTO_COMPACT_WINDOW'
mf = cc.mf


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(KEY, raising=False)


def _ctx(root, local, run_config=False, **run_cfg):
    """(sim, ctx) of a #79-shaped sim: main ctx 175000 tokens. local = True adds --projects-dir (local mode)."""
    sim = harness_sim.Sim(root)
    if run_config:
        sim.set_run_config(run_cfg.get('window'))
    sim.main_bash('echo ctx')
    sim.t += 10
    sim.main.append(mf._asst(sim.t, 'mmctx', [mf._tu('tu_ctx', 'Bash', command='echo big')], inp=100, cr=100_000,
                             cc=74_900))
    sim.main.append(mf._result(sim.t + 3, 'tu_ctx', 'ok'))
    sim.t += 10
    sim.flush()
    import server
    extra = ('--projects-dir', str(sim.root / 'home' / '.claude' / 'projects' / mf.PROJ)) if local else ()
    ctx = collect.load_ctx(server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args(*extra)]))
    assert ctx.mode == ('local' if local else 'live')
    return sim, ctx


def _put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'env': {KEY: value}}), encoding='utf-8')


def _files(sim):
    r = sim.root
    return (r / 'laiath' / '.claude' / 'settings.local.json', r / 'laiath' / '.claude' / 'settings.json',
            r / 'home' / '.claude' / 'settings.json')


def _render(tmp_path, h):
    """The main ctx card (label, value, smalls, title) the page draws for the compact fields of header h."""
    def patch(hd):
        hd.update(ctx_main_pct=h['ctx_main_pct'], ctx_main_tokens=h['ctx_main_tokens'], ctx_main_window=h['ctx_main_window'],
                  ctx_main_compact_window=h['ctx_main_compact_window'], ctx_main_compact_pct=h['ctx_main_compact_pct'],
                  ctx_main_compact_source=h.get('ctx_main_compact_source'), ctx_sub=None)
    cards = cc._cards(tmp_path, patch)
    return cards[[x['label'] for x in cards].index('main ctx')]


def test_none_is_default_local_and_rendered(tmp_path):
    sim, ctx = _ctx(tmp_path / 'w', local=True)
    h = collect.header(ctx)
    assert h['ctx_main_tokens'] == 175_000
    assert h['ctx_main_compact_window'] is None and h['ctx_main_compact_pct'] is None
    assert h['ctx_main_compact_source'] == 'default'
    c = _render(tmp_path / 'r', h)
    assert 'not configured (default)' in json.dumps(c)
    assert 'unknown' not in json.dumps(c)


def test_settings_precedence_local(tmp_path, monkeypatch):
    sim, ctx = _ctx(tmp_path / 'w', local=True)
    local, project, user = _files(sim)
    cw = lambda: collect._compact_window(ctx, {})  # noqa: E731
    _put(local, '111000')
    _put(project, 222000)
    _put(user, ' 333000 ')
    monkeypatch.setenv(KEY, '444000')
    assert cw() == (111000, 'settings.local.json')
    local.unlink()
    assert cw() == (222000, 'project settings.json')
    project.unlink()
    assert cw() == (333000, 'user settings.json')
    user.unlink()
    assert cw() == (444000, 'env')
    monkeypatch.delenv(KEY)
    assert cw() == (None, 'default')
    # run_config / resolve_meta values win over every settings / env source
    _put(local, '111000')
    monkeypatch.setenv(KEY, '444000')
    assert collect._compact_window(ctx, {'auto_compact_window': 99_000}) == (99_000, 'resolve_meta')
    # header carries the winner
    h = collect.header(ctx)
    assert h['ctx_main_compact_window'] == 111_000 and h['ctx_main_compact_source'] == 'settings.local.json'
    assert h['ctx_main_compact_pct'] == round(100 * 175_000 / 111_000)
    # home None / laiath None / a laiath dir with no .claude dir: nothing raises, the lookup falls through
    bare = tmp_path / 'bare'
    bare.mkdir()
    for name, attr, val in (('home-none', 'home', None), ('laiath-none', 'laiath', None), ('laiath-bare', 'laiath', str(bare))):
        sim2, ctx2 = _ctx(tmp_path / name, local=True)
        local2, project2, user2 = _files(sim2)
        for p in ((user2,) if attr == 'home' else (local2, project2)):  # only the files the row must not reach
            _put(p, '555000')
        setattr(ctx2.args, attr, val)
        monkeypatch.setenv(KEY, '444000')
        assert collect._compact_window(ctx2, {}) == (444000, 'env'), name
        monkeypatch.delenv(KEY)
        assert collect._compact_window(ctx2, {}) == (None, 'default'), name


def test_invalid_values_skipped(tmp_path, monkeypatch):
    sim, ctx = _ctx(tmp_path / 'w', local=True)
    local, project, user = _files(sim)
    _put(project, 222000)
    for bad in ('abc', '', '0', 0, -5, True, 12.5, '12.5', None, [350000]):
        _put(local, bad)
        assert collect._compact_window(ctx, {}) == (222000, 'project settings.json'), repr(bad)
    local.write_text('{not json', encoding='utf-8')  # malformed file
    assert collect._compact_window(ctx, {}) == (222000, 'project settings.json')
    local.write_text(json.dumps({'env': 'x'}), encoding='utf-8')  # env is not an object
    assert collect._compact_window(ctx, {}) == (222000, 'project settings.json')
    project.unlink()
    monkeypatch.setenv(KEY, 'many')  # invalid env value: not a hit
    assert collect._compact_window(ctx, {}) == (None, 'default')


def test_nonlocal_modes_ignore_env_and_settings(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY, '444000')
    for mode in ('dump', 'live'):
        sim, ctx = _ctx(tmp_path / mode, local=False)
        for p in _files(sim):
            _put(p, '555000')
        if mode == 'dump':
            ctx.mode = 'dump'  # an external dump layout: run_config.json absent
        h = collect.header(ctx)
        assert h['ctx_main_tokens'] == 175_000, mode
        assert h['ctx_main_compact_window'] is None and h['ctx_main_compact_source'] is None, mode
        c = _render(tmp_path / f'r-{mode}', h)
        assert 'auto-compact window unknown' in json.dumps(c) and 'not configured' not in json.dumps(c), mode


def test_dump_with_run_config_and_no_window_is_default(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY, '444000')
    sim, ctx = _ctx(tmp_path / 'n', local=False, run_config=True, window=None)
    ctx.mode = 'dump'
    assert collect._compact_window(ctx, {}) == (None, 'default')  # the build wrote run_config.json with no window
    sim, ctx = _ctx(tmp_path / 'w', local=False, run_config=True, window=350_000)
    ctx.mode = 'dump'
    assert collect._compact_window(ctx, {}) == (350_000, 'run_config')
    h = collect.header(ctx)
    assert h['ctx_main_compact_window'] == 350_000 and h['ctx_main_compact_source'] == 'run_config'
    c = _render(tmp_path / 'r', h)
    assert c['value'] == '50%' and c['smalls'] == ['of auto-compact 350.0k (model 1.00M)']
    assert '(from run_config)' in c['title']


def test_known_window_title_names_source_rendered(tmp_path):
    h = dict(ctx_main_pct=18, ctx_main_tokens=175_000, ctx_main_window=1_000_000, ctx_main_compact_window=350_000,
             ctx_main_compact_pct=50, ctx_main_compact_source='env')
    c = _render(tmp_path / 'r', h)
    assert c['value'] == '50%' and c['smalls'] == ['of auto-compact 350.0k (model 1.00M)']
    assert '(from env)' in c['title'] and 'unknown' not in json.dumps(c)


def test_ctx_star_default_and_unknown(tmp_path):
    base = dict(ctx_main_pct=88, ctx_main_tokens=175_000, ctx_main_window=200_000, ctx_main_compact_window=None,
                ctx_main_compact_pct=None)
    c = _render(tmp_path / 'd', dict(base, ctx_main_compact_source='default'))
    assert c['value'] == '88%*' and all('(' not in x for x in c['smalls'])
    assert 'not configured (default)' in c['title']
    c = _render(tmp_path / 'u', dict(base, ctx_main_compact_source=None))
    assert c['value'] == '88%*' and all('(' not in x for x in c['smalls'])
    assert 'auto-compact window unknown' in c['title']
    c = _render(tmp_path / 'k', dict(base, ctx_main_pct=18, ctx_main_window=1_000_000, ctx_main_compact_window=350_000,
                                     ctx_main_compact_pct=50, ctx_main_compact_source='env'))
    assert '*' not in c['value'] and c['value'] == '50%'
