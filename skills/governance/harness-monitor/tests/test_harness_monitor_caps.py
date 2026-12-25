# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP17 (L25): table row caps (10 visible rows, scroll, sticky header) + Agents table."""
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
from test_harness_monitor_sim import snaps  # noqa: E402,F401

PAGE = HERE.parent / 'scripts' / 'static' / 'index.html'
NEEDS_CHROME = pytest.mark.skipif(not hs.CHROME.exists(), reason='Chrome not installed')


def _t():
    return PAGE.read_text(encoding='utf-8')


def test_caprows_measured_and_applied_to_every_table():
    t = _t()
    assert 'function capRows(' in t
    body = t[t.index('function capRows('):]
    body = body[:body.index('\n}') ]
    assert 'rows[n-1].offsetTop' in body and 'offsetHeight' in body and 'overflowY' in body
    assert 'px' in body and not re.search(r'maxHeight=\s*[\'"]?\d', body)  # measured, no constant
    tb = t[t.index('function table('):t.index('function capRows(')]
    assert 'capRows(w,10)' in tb
    for tid in ('t-sub', 't-vc', 't-vp', 't-prob', 't-ag'):
        assert 'id="%s"' % tid in t or "'%s'" % tid in t
    assert "table(t,valCols(" in t and "table(document.getElementById('t-prob')" in t
    assert "table(document.getElementById('t-ag')" in t and "table(t,[" in t


def test_agents_table_and_css():
    t = _t()
    assert 'id="t-ag"' in t
    ag = t[t.index('function renderAgents'):]
    ag = ag[:ag.index('\n}')]
    assert 'current_agents' in ag and 'running_s' in ag and 'fmtDur' in ag
    assert re.search(r'^th\{[^}]*position:sticky', t, re.M)
    m = re.search(r'^#dg\{([^}]*)\}', t, re.M)
    assert m and 'overflow:auto' in m.group(1) and 'max-height' not in m.group(1)
    assert "root.style.maxHeight=list.length>10?(Math.round(svg.getBoundingClientRect().top-root.getBoundingClientRect().top+root.scrollTop)+4+10*RH)+'px':''" in t


def test_agents_table_has_model_column():
    t = _t()
    ag = t[t.index('function renderAgents'):]
    ag = ag[:ag.index('\n}')]
    assert "{h:'model',f:function(r){return val(r.model);},cls:'nw'}" in ag
    assert ag.index("h:'agent'") < ag.index("h:'model'") < ag.index("h:'description'") < ag.index("h:'running for'")
    assert 'innerHTML' not in ag
    tb = t[t.index('function table('):t.index('function capRows(')]
    assert 'textContent' in t[t.index('function el('):t.index('function el(') + 300] and 'innerHTML' not in tb


@NEEDS_CHROME
def test_dom_big_scenario_scrolls_and_small_does_not(snaps, tmp_path):  # noqa: F811
    snaps('S9c')
    r = hs.dom_probe(snaps.cache['S9c_path'], tmp_path / 'big')
    assert r and not r['errors']
    for tid in ('t-sub',):
        rows = r['tables'][tid]
        sc = r['tables'][tid + '_scroll']
        if len(rows) > 10:
            assert sc['sh'] > sc['ch'] and sc['oy'] == 'auto', (tid, sc)
    assert any(len(r['tables'][t]) > 10 for t in ('t-sub', 't-prob'))
    snaps('S4')
    r4 = hs.dom_probe(snaps.cache['S4_path'], tmp_path / 's4')
    for tid in ('t-sub', 't-vc', 't-vp'):
        sc = r4['tables'][tid + '_scroll']
        if sc and len(r4['tables'][tid]) <= 10:
            assert sc['sh'] <= sc['ch'] + 1, (tid, sc)


@NEEDS_CHROME
def test_dom_dg_cap_from_rendered_rows(snaps, tmp_path):  # noqa: F811
    import json
    snaps('S4')
    s = json.loads(Path(snaps.cache['S4_path']).read_text(encoding='utf-8'))
    exps = [dict(id=f'exp:e{i}', parent='hyp:0', label=f'e{i}', tooltip='', status='done', kind='experiment', sub=None,
                 cmd='cmd', conclusion=None, note=None) for i in range(15)]
    hyp = dict(id='hyp:0', parent='bug', label='h', tooltip='h', status='open', kind='hypothesis', sub=None, cmd=None, conclusion=None, note=None)
    bug = dict(id='bug', parent=None, label='bug', tooltip='bug', status='', kind='bug', sub=None, cmd=None, conclusion=None, note=None)
    nodes = [bug, hyp] + exps
    dg = s['debug_graph']
    dg['nodes'] = nodes
    for g in dg.get('graphs') or []:
        g['nodes'] = nodes
        g['live'] = True
    f = tmp_path / 'snap15.json'
    f.write_text(json.dumps(s), encoding='utf-8')
    r = hs.dom_probe(f, tmp_path / 'p15')
    assert r and not r['errors']
    assert r['dg']['svgTop'] > 0 and r['dg']['maxH'] == f"{r['dg']['svgTop'] + 444}px", r['dg']
    shots = Path(__file__).resolve().parents[4] / '.laiath' / 'tmp' / 'shots'
    shots.mkdir(parents=True, exist_ok=True)
    try:
        import shutil
        shutil.copy(tmp_path / 'p15' / 'probe.png', shots / 'r2_FIX15_dg15.png')
    except OSError:
        pass
