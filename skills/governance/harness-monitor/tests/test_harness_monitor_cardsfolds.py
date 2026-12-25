# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Header cards, compactions-by-agent-type table, Problems / Skills used folds (task
10-29-harness-monitor-compact-card-problem-status, WP3; plan.md K5, K6, K7).

Page only: node DOM stub over a real fixture snapshot (server.py --once -> render_static.py), reusing the stub of the
problems page test and the card walker of the ctx card test.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_harness_monitor_problemspage as pp  # noqa: E402
from test_harness_monitor_ctxcard import _cards  # noqa: E402
from test_harness_monitor_newest import HM, NOW, mf  # noqa: E402

INDEX = HM / 'static' / 'index.html'

_STUB = (pp._STUB.replace("'t-skills','t-ag'", "'t-skills','t-comp','t-ag'")
         .replace('render,renderProblems,renderSkills', 'render,renderCompactions,renderProblems,renderSkills'))
assert _STUB != pp._STUB


@pytest.fixture(scope='module')
def page(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('cf')
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', NOW)
    out = tmp_path / 'out'
    subprocess.run([sys.executable, str(HM / 'server.py'), '--home', str(root / 'home'), '--laiath',
                    str(root / 'laiath'), '--artifacts', str(root / 'artifacts'), '--out', str(out), '--once',
                    '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}'],
                   check=True, timeout=120)
    p = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(HM / 'render_static.py'), '--snapshot', str(out / 'snapshot.json'), '--out', str(p)],
                   check=True, timeout=60)
    return p


def _run(page, body):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    r = subprocess.run([node, '-e', _STUB.replace('%BODY%', body), str(page)], capture_output=True, text=True, encoding='utf-8',
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_compactions_card_rendered(tmp_path):
    def with_comp(h):
        h.update(ctx_main_pct=25, ctx_main_tokens=50_000, ctx_main_window=200_000, ctx_sub=None,
                 compactions_main=5, compactions_sub=15, compactions_sub_by=dict(debug=1, plan=6, check=2))
    cards = _cards(tmp_path / 'a', with_comp)
    labels = [c['label'] for c in cards]
    i = labels.index('main ctx')
    assert labels.index('cases pass') + 1 == i and labels[i + 1] == 'compactions'
    k = cards[i + 1]
    assert k['value'] == 'main 5' and k['smalls'] == ['sub 15']
    assert k['title'] == 'debug 1, plan 6, check 2'
    assert cards[i]['value'] == '25%*' and cards[i]['smalls'] == ['50.0k / 200.0k']  # WP5c: no ctx_main_compact_window
    assert 'compaction' not in json.dumps(cards[i])

    def none(h):
        h.update(ctx_main_pct=None, ctx_main_tokens=None, ctx_main_window=None, ctx_sub=None,
                 compactions_main=0, compactions_sub=0, compactions_sub_by={})
    cards = _cards(tmp_path / 'b', none)
    labels = [c['label'] for c in cards]
    k = cards[labels.index('main ctx') + 1]
    assert k['label'] == 'compactions' and k['value'] == 'main 0' and k['smalls'] == ['sub 0']
    assert k['title'] == 'no subagent compactions'
    assert cards[labels.index('main ctx')]['smalls'] == []


def test_compactions_table_rows(page):
    out = _run(page, """
const s=base();
s.header.compactions_main=5;s.header.compactions_sub=15;
s.header.compactions_sub_by={debug:1,implement:1,check:2,'red-team':3,plan:6,scope:1,research:1};
M.render(s);
out.rows=trs('t-comp').map(r=>r.children.map(c=>c.textContent));
out.th=[];walk(ids['t-comp'],n=>{if(n.tag==='th')out.th.push(n.textContent);});
const z=base();z.header.compactions_main=0;z.header.compactions_sub=0;z.header.compactions_sub_by={};
M.render(z);out.zero=trs('t-comp').map(r=>r.children.map(c=>c.textContent));
const q=base();q.header.compactions_main=0;q.header.compactions_sub_by={plan:2};
M.render(q);out.first=trs('t-comp').map(r=>r.children.map(c=>c.textContent));
""")
    assert out['th'] == ['agent type', 'compactions']
    assert out['rows'] == [['main', '5'], ['plan', '6'], ['red-team', '3'], ['check', '2'], ['debug', '1'],
                           ['implement', '1'], ['research', '1'], ['scope', '1']]
    assert out['zero'] == [['main', '0']]
    assert out['first'] == [['main', '0'], ['plan', '2']]


def test_section_order_and_folds():
    html = INDEX.read_text(encoding='utf-8')
    assert (html.index('id="s-prob"') < html.index('id="s-skills"') < html.index('id="s-comp"')
            < html.index('id="s-ag"'))
    assert '<section id="s-comp"><h2>Compactions by agent type</h2><div id="t-comp"></div></section>' in html
    # closed by default: no `open` attribute on the <details>
    assert ('<section id="s-prob"><details id="prob-fold"><summary><h2>Problems</h2></summary>'
            '<div id="t-prob"></div></details></section>') in html
    assert ('<section id="s-skills"><details id="skills-fold"><summary><h2>Skills used</h2></summary>'
            '<div id="t-skills"></div></details></section>') in html
    for fid in ('prob-fold', 'skills-fold'):
        assert re.search(r'<details id="%s"(?![^>]*\bopen\b)' % fid, html)
    # the script never touches their open state, so the 60 s poll keeps a fold the user opened
    script = [m for m in re.findall(r'<script>([\s\S]*?)</script>', html)][-1]
    assert 'prob-fold' not in script and 'skills-fold' not in script
    # summary style rule: both selectors in the cursor list and the h2 inline list
    css = html[:html.index('</style>')]
    # (later sections, e.g. #s-skst, may join the same lists after these two selectors)
    assert re.search(r'#s-prob>details>summary,#s-skills>details>summary[^{]*\{cursor:pointer\}', css)
    assert re.search(r'#s-prob>details>summary h2,#s-skills>details>summary h2[^{]*\{display:inline\}', css)
    # Problems row click / graph link / fixed-height scroll keeping stay: table() call unchanged
    assert "table(document.getElementById('t-prob')" in script
