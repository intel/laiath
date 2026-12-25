# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Part L page half, rewritten for the usage view (task 11-01-harness-live-capture-hang, WP25b; plan.md C-USEPANEL rev12).

Runs index.html in the artpage node stub DOM (copied and extended with the `live-fold`, `live-means`, `live-uses` and
`t-skills` elements) on the fixture snapshot with a hand-made `live_evidence` block `{uses, cards}` and `skills_used`
rows overlaid. `live=True` makes the page fetch the snapshot (staticMode false), `live=False` embeds it (staticMode true).
Node is required (no skips). Nothing here spawns by itself beyond the single `node -e` of `_run` (one process per call,
no loop; each test makes at most three calls).
"""
import copy
import json
import re
import subprocess

from test_harness_monitor_artpage import (INDEX, VENDOR, _need_node, base, heavy,  # noqa: F401
                                          _STUB as _ART_STUB, render_static)

_STUB = (_ART_STUB
         .replace("'art','art-fold','art-modal']",
                  "'art','art-fold','art-modal','t-skills','live-fold','live-means','live-uses']")
         .replace("ids['art-fold'].open=false;", "ids['art-fold'].open=false;ids['live-fold'].open=false;"))
assert _STUB != _ART_STUB and "'live-fold'" in _STUB and "'t-skills'" in _STUB  # the stub edits applied


def _run(tmp_path, snapshot, driver, live=True, name='p'):
    snap = tmp_path / (name + '.json')
    snap.write_text(json.dumps(snapshot, ensure_ascii=False), encoding='utf-8')
    page = tmp_path / (name + '.html')
    page.write_text(render_static.render_snapshot(snap), encoding='utf-8')
    cf = tmp_path / (name + '.cfg.json')
    cf.write_text(json.dumps(dict(page=str(page), live=live, files={}, vendor=str(VENDOR))), encoding='utf-8')
    r = subprocess.run([_need_node(), '-e', _STUB.replace('%DRIVER%', driver), str(cf)], capture_output=True,
                       text=True, encoding='utf-8', timeout=90)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _use(means, group, oc, outcome, **kw):
    u = {'t': 1000, 'means': means, 'group': group, 'detail': '-', 'by': 'run V10', 'case': 'V10', 'outcome': outcome,
         'oc': oc, 'frames': [], 'fsum': None, 'dir': '-', 'href': None}
    u.update(kw)
    return u


def _ent(image, pid, cls, count, top):
    return {'image': image, 'pid': pid, 'class': cls, 'count': count, 'top': top}


# Shaped like the mockup's `uses` / `cards` arrays (mockup/live.html), newest first.
USES = [
    _use('cap-timeout capture', 'auto', 'ok', 'ok · 2 targets · spinning 3 · blocked 5', t=1700, detail='proc_snapshot.py hang',
         by='run V10 (2520s cap)', dir='runs/V10-1-capture', href='/capture/V10-1-capture/summary.json',
         frames=[_ent('laiath-api', 4127, 'spinning', 3, ['ze_memory_provider_free', 'level_zero::Context::free']),
                 _ent('laiath-api', 4127, 'blocked', 5, ['futex_wait'])],
         fsum={'targets': 1, 'spinning': 3, 'gpu_wait': 0}),
    _use('agent capture', 'agent', 'ok', 'ok', t=1600, detail='proc_snapshot.py hang', by='debug a68310fd #2',
         frames=[_ent('python3', 4242, 'spinning', 1, ['a', 'b']), _ent('gpu-app', 4300, 'gpu-wait', 1, ['c'])],
         fsum={'targets': 2, 'spinning': 1, 'gpu_wait': 1}, dir='runs/a-capture', href='/capture/a-capture/summary.json'),
    _use('moment dump', 'auto', 'ok', 'ok · signal DEADLINE-MISS cpu_expert.join 32ms · 2 dumps', t=1500,
         frames=[_ent('moment-1.txt', None, 'moment', 1, ['cpu_expert::join']),
                 _ent('moment-2.txt', None, 'moment', 1, ['run_layer'])], fsum=None, dir='runs/m-capture/moment'),
    _use('cap-timeout capture', 'auto', 'ok', 'ok · no frames', t=1400, detail='proc_snapshot.py hang'),
    _use('experiment capture', 'exp', 'ok', 'ok · frames not readable here (/w/runs/x-capture)', t=1300, by='runner exp-20',
         dir='/w/runs/x-capture'),
    _use('agent probe', 'agent', 'hit', 'ok hits 7 end hit-limit detached yes', t=1200, detail='proc_snapshot.py probe',
         by='debug a68310fd #2'),
    _use('moment dump', 'auto', 'failed', 'failed: no-dump-after-signal · no frames', t=1100, case='V14',
         dir='runs/V14-20261101T075622Z-capture/moment'),
    _use('agent capture', 'agent', 'proc-only', 'partial: attach-failed/ptrace_scope · no frames', t=1050,
         detail='proc_snapshot.py hang'),
    _use('missed', 'miss', 'missed', 'missed: diagnosed a TIMEOUT case with no capture or probe', t=1000,
         by='debug ae5944a6 #3'),
]


def _card(means, label, group, used, split):
    return {'means': means, 'label': label, 'group': group, 'used': used, 'split': split}


CARDS = [
    _card('cap-timeout capture', 'Cap-timeout capture', 'auto', 3, [['ok', 2], ['proc-only', 1]]),
    _card('moment dump', 'Moment dump', 'auto', 2, [['ok', 1], ['failed', 1]]),
    _card('agent capture', 'Agent capture', 'agent', 0, []),
    _card('agent probe', 'Agent probe', 'agent', 1, [['hit', 1]]),
    _card('experiment capture', 'Experiment capture', 'exp', 1, [['ok', 1]]),
    _card('missed', 'Missed', 'miss', 1, []),
]
LE = {'uses': USES, 'cards': CARDS}
HEADS = ['Time', 'Means', 'By', 'Case', 'Outcome', 'Evidence']


def _ref(tool, what, aid='a1', seg=1, typ='debug'):
    return {'aid': aid, 'seg': seg, 'type': typ, 'tool': tool, 'what': what, 't': 5}


def _skills_rows():
    inv = [_ref('Skill', 'live-capture'), _ref('Bash', 'python proc_snapshot.py hang', seg=2),
           _ref('Bash', 'python x.py', 'm', 'MAIN', 'main')]
    con = [_ref('Read', 'skills/debug/live_capture/SKILL.md')]
    dev = [_ref('Edit', 'skills/debug/live_capture/proc_snapshot.py', 'i1', 3, 'implement')]
    return [{'skill': 'live-capture', 'calls': 3, 'invoked': 3, 'consulted': 1, 'developed': 1,
             'agents': [{'type': 'debug', 'invoked': 2, 'consulted': 1, 'developed': 0},
                        {'type': 'implement', 'invoked': 0, 'consulted': 0, 'developed': 1}],
             'refs': {'invoked': inv, 'consulted': con, 'developed': dev}},
            {'skill': 'S-9', 'calls': 0, 'invoked': 0, 'consulted': 2, 'developed': 0, 'agents': [],
             'refs': {'invoked': [], 'consulted': [_ref('Read', 'a.md'), _ref('Read', 'b.md')], 'developed': []}}]


def _snap(base, **kw):
    s = copy.deepcopy(base)
    s.update(kw)
    return s


_ROWS = ("const cells=(id)=>find(ids[id],n=>n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')"
         ".map(r=>r.children.map(c=>c.textContent));\n"
         "const trs=(id)=>find(ids[id],n=>n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td');\n")
_CJK = re.compile('[\u3000-\u9fff\uff00-\uffef]')


@heavy
def test_live_panel_english_heading(tmp_path, base):
    html = INDEX.read_text(encoding='utf-8')
    assert '<section id="s-live"><details id="live-fold"><summary><h2>Live debug usage</h2></summary>' in html
    assert re.search(r'<details id="live-fold"(?![^>]*\bopen\b)', html)
    sec = html[html.index('<section id="s-live">'):]
    sec = sec[:sec.index('</section>')]
    assert 'id="live-means" class="means"' in sec and 'id="live-uses"' in sec
    assert sec.index('live-means') < sec.index('live-uses')
    assert 'live-caps' not in html and 'live-calls' not in html
    js = html[html.rindex('<script>'):]
    assert 'live-fold' not in js   # the script never touches the fold, so a user-opened fold survives the poll
    assert 'live_evidence' in re.search(r"var TOP_KEYS=\[([^\]]*)\]", js).group(1)
    assert '#s-live>details>summary' in html
    src = js[js.index('function liveBox'):js.index('// Compactions by agent type')]
    assert not _CJK.search(sec) and not _CJK.search(src)   # no Chinese character in the panel markup or its renderer
    s = _snap(base, live_evidence=LE)
    d = _run(tmp_path, s, "return {open:ids['live-fold'].open,rows:find(ids['live-uses'],n=>n.tag==='tr').length,"
                          "cards:find(ids['live-means'],n=>hasCls(n,'card')).length};")
    assert d['open'] is False and d['rows'] > 0 and d['cards'] == 6   # rendered into the closed fold, never opened
    # C-USEPANEL style rules: a page that drops them renders black missed rows / unstyled cards and would still pass the rest
    css = html[html.index('<style>'):html.index('</style>')]
    miss = re.search(r'tr\.miss td\s*\{([^}]*)\}', css)
    assert miss and re.search(r'(?<![-\w])color\s*:', miss.group(1))
    means = re.search(r'(?<![\w.-])\.means\s*\{([^}]*)\}', css)
    assert means and re.search(r'display\s*:\s*(flex|grid)', means.group(1))


def _collector_section(tmp_path):
    """The real `collect.live_evidence_section` on a tmp task: a run-record capture dir whose summary.json has groups, an
    agent call whose LIVE-CAPTURE line names a dir with groups, and a debug unit that only grepped the tool (a miss)."""
    import collect
    from test_harness_monitor_capturemiss import GREP_CMD, _cap_dir, _debug, _misses, _rec, _sim
    root = tmp_path / 'sim'
    root.mkdir()
    sim = _sim(root)

    def summary(d, image, pid, cls, count, top):
        d.mkdir(parents=True)
        (d / 'summary.json').write_text(json.dumps({'targets': [{'image': image, 'pid': pid, 'groups': [
            {'class': cls, 'count': count, 'top': top}]}]}), encoding='utf-8')

    summary(sim.td / 'runs' / 'V01-20261030T000000Z-capture' / 'evidence-1', 'laiath-api', 4127, 'spinning', 3,
            ['ze_memory_provider_free', 'level_zero::Context::free'])
    assert _cap_dir(sim).endswith('-capture')
    evid = _cap_dir(sim) + '/evidence-1'
    _rec(sim, capture=[dict(kind='hang', status='ok', dir=evid, reason='hang')],
         stuck=dict(kind='hang', reason='spinning', captures=[evid]))
    agent_dir = sim.td / 'agentcap'
    summary(agent_dir, 'python3', 4242, 'blocked', 2, ['futex_wait'])
    sim.agent('debug', 'SUBTASK: t6\nV10 hangs, find the root cause',
              [('Bash', dict(command='python skills/debug/live_capture/proc_snapshot.py hang --case-tag V10'))],
              handback='Verdict: fixed',
              results='LIVE-CAPTURE kind=hang status=ok dir=%s summary=- reason=-' % agent_dir.as_posix())
    _debug(sim, [('Bash', dict(command=GREP_CMD))])
    _rows, ctx = _misses(sim, root)
    return collect.live_evidence_section(ctx)


@heavy
def test_live_panel_rows(tmp_path, base):
    s = _snap(base, live_evidence=LE)
    d = _run(tmp_path, s, _ROWS + """
const t=trs('live-uses');
const pills=(r)=>find(r.children[1],n=>n.tag==='span'&&hasCls(n,'pill')).map(n=>n.className);
const heads=(r)=>find(r.children[4],n=>n.tag==='span').map(n=>n.className+':'+n.textContent);
return {heads:find(ids['live-uses'],n=>n.tag==='th').map(h=>h.textContent),cells:cells('live-uses'),
  cls:t.map(r=>r.className),pills:t.map(pills),oc:t.map(heads),open:ids['live-fold'].open};""")
    assert d['heads'] == HEADS
    assert [c[3] for c in d['cells']] == [u['case'] for u in USES]   # rows keep the le.uses order
    assert d['cells'][0][2] == 'run V10 (2520s cap)'
    assert d['cells'][0][1] == 'cap-timeout capture · proc_snapshot.py hang'
    assert d['pills'][0] == ['pill auto'] and d['pills'][1] == ['pill agent'] and d['pills'][4] == ['pill exp']
    assert d['cells'][0][0] != '-'                                     # fmtTime of the epoch
    assert d['cells'][1][1] == 'agent capture · proc_snapshot.py hang'
    assert d['cells'][2][1] == 'moment dump'                           # detail '-' adds nothing
    miss = d['cells'][-1]
    assert d['cls'][-1] == 'miss' and miss[1] == 'MISSED' and d['pills'][-1] == []
    assert all(c == '' for c in d['cls'][:-1])
    assert miss[4].startswith('missed: diagnosed a TIMEOUT case')
    assert d['oc'][6] == ['bad:failed']                                # the outcome head is coloured by oc
    assert d['oc'][0] == ['ok:ok'] and d['oc'][5] == ['ok:ok'] and d['oc'][7] == ['warnc:partial']
    assert d['open'] is False
    # a snapshot without `uses` (older snapshot) or with empty lists renders 'none' and does not throw
    old = _snap(base)
    old.pop('live_evidence', None)
    for snap in (old, _snap(base, live_evidence={'uses': [], 'cards': []})):
        e = _run(tmp_path, snap, "return {a:ids['live-uses'].textContent,b:ids['live-means'].textContent};")
        assert e == {'a': 'none', 'b': 'none'}
    # RT-R10-06: the section the collector really builds (not the hand-made LE) reaches the page as rows and cards
    sec = _collector_section(tmp_path)
    assert {u['means'] for u in sec['uses']} == {'cap-timeout capture', 'agent capture', 'missed'}
    assert all(u['frames'] for u in sec['uses'] if u['means'] != 'missed')
    r = _run(tmp_path, _snap(base, live_evidence=sec), _ROWS + """
const stk=find(ids['live-uses'],n=>n.tag==='details'&&hasCls(n,'stk')).map(d=>find(d,n=>n.tag==='summary')[0].textContent);
const cards=find(ids['live-means'],n=>hasCls(n,'card')).map(c=>byCls(c,'cv').length);
const miss=trs('live-uses').filter(t=>t.className==='miss').map(t=>t.children.map(c=>c.textContent));
return {stk,cards,miss};""", name='collected')
    assert len(r['stk']) == 2 and all(x.startswith('top frames (') for x in r['stk'])
    assert r['cards'] == [1] * 6
    assert len(r['miss']) == 1 and r['miss'][0][1] == 'MISSED'


@heavy
def test_live_panel_cards(tmp_path, base):
    driver = """
const cs=find(ids['live-means'],n=>hasCls(n,'card'));
return cs.map(c=>({cls:c.className,cl:byCls(c,'cl')[0].textContent,cv:byCls(c,'cv')[0].textContent,
  sub:byCls(c,'sub')[0].textContent,spans:find(byCls(c,'sub')[0],n=>n.tag==='span').map(n=>n.className),
  pills:find(byCls(c,'cl')[0],n=>hasCls(n,'pill')).map(n=>n.className+':'+n.textContent)}));"""
    d = _run(tmp_path, _snap(base, live_evidence=LE), driver)
    assert len(d) == 6
    assert [c['cl'].split(' ')[0] for c in d] == ['Cap-timeout', 'Moment', 'Agent', 'Agent', 'Experiment', 'Missed']
    assert d[0]['cv'].startswith('3') and d[0]['cv'] == '3 used'
    assert d[0]['sub'] == '2 ok · 1 proc-only' and d[0]['spans'] == ['ok', 'warnc']
    assert d[0]['pills'] == ['pill auto:auto'] and d[2]['pills'] == ['pill agent:proc_snapshot']
    assert d[3]['pills'] == ['pill agent:proc_snapshot probe'] and d[4]['pills'] == ['pill exp:runner']
    assert d[1]['sub'] == '1 ok · 1 failed' and d[1]['spans'] == ['ok', 'bad']
    assert d[2]['cv'] == '0 used' and d[2]['sub'] == 'not used'
    assert d[3]['sub'] == '1 hit'
    assert d[5]['cv'] == '1 should have used' and d[5]['cls'] == 'card bad' and d[5]['pills'] == []
    assert all(c['cls'] == 'card' for c in d[:5])
    # a Missed card with nothing missed is not red
    zero = copy.deepcopy(LE)
    zero['cards'][5]['used'] = 0
    z = _run(tmp_path, _snap(base, live_evidence=zero), driver, name='zero')
    assert z[5]['cls'] == 'card' and z[5]['sub'] == 'not used'
    # a snapshot without `cards` renders 'none'
    e = _run(tmp_path, _snap(base, live_evidence={'uses': USES}), "return ids['live-means'].textContent;", name='nocards')
    assert e == 'none'


@heavy
def test_live_panel_frames_expand(tmp_path, base):
    s = _snap(base, live_evidence=LE)
    d = _run(tmp_path, s, _ROWS + """
return trs('live-uses').map(r=>{
  const ds=find(r.children[4],n=>n.tag==='details');
  return {n:ds.length,cls:ds.map(x=>x.className),open:ds.map(x=>x.attrs.open),
    sum:ds.map(x=>find(x,n=>n.tag==='summary')[0].textContent),
    b:ds.length?find(ds[0],n=>n.tag==='b').map(x=>x.textContent):[],
    pre:ds.length?find(ds[0],n=>hasCls(n,'frames')).map(x=>x.tag+':'+x.textContent):[]};});""")
    # row 0: one target, 3 spinning (the mockup text)
    assert d[0]['n'] == 1 and d[0]['cls'] == ['stk'] and d[0]['open'] == [None]   # closed: no open attribute
    assert d[0]['sum'] == ['top frames (laiath-api pid 4127, 3 spinning)']
    assert d[0]['b'] == ['spinning ×3 laiath-api pid 4127', 'blocked ×5 laiath-api pid 4127']
    assert d[0]['pre'] == ['pre:spinning ×3 laiath-api pid 4127\n  ze_memory_provider_free\n  level_zero::Context::free\n'
                           'blocked ×5 laiath-api pid 4127\n  futex_wait\n']
    # row 1: two entries, first spinning python3 pid 4242, 2 targets, 1 spinning, 1 gpu-wait
    assert d[1]['sum'] == ['top frames (python3 pid 4242 +1 target(s), 1 spinning, 1 gpu-wait)']
    assert d[1]['b'] == ['spinning ×1 python3 pid 4242', 'gpu-wait ×1 gpu-app pid 4300']
    assert d[1]['pre'] == ['pre:spinning ×1 python3 pid 4242\n  a\n  b\ngpu-wait ×1 gpu-app pid 4300\n  c\n']
    # row 2: a moment dump, fsum null
    assert d[2]['sum'] == ['moment dump (2 file(s))'] and d[2]['b'] == ['moment ×1 moment-1.txt', 'moment ×1 moment-2.txt']
    # no frames (ok · no frames), frames not readable, probe, failed moment, proc-only, missed: no details at all
    for i in (3, 4, 5, 6, 7, 8):
        assert d[i]['n'] == 0, i
    # the outcome text says why a row has no frames
    c = _run(tmp_path, s, _ROWS + "return cells('live-uses').map(r=>r[4]);", name='why')
    assert c[3] == 'ok · no frames'
    assert c[4] == 'ok · frames not readable here (/w/runs/x-capture)'
    # RT-R12-07: the table is rebuilt every poll; a frames block the reader opened stays open, the others stay closed
    # (the stub records the page's poll timer and never runs it: this test runs it, which renders the same snapshot again)
    o = _run(tmp_path, s, """
const det=()=>find(ids['live-uses'],n=>n.tag==='details'&&hasCls(n,'stk'));
const before=det(),d0=before[0];
d0.open=true;d0.ontoggle();                        // the reader opens row 0 (the property form, like mwOpen)
const polls=timers.filter(t=>t.f.name==='poll');
polls[polls.length-1].f();await settle();          // next poll: render() rebuilds every row
const after=det();
return {n:[before.length,after.length],fresh:after[0]!==d0,open:after.map(d=>d.open),
  closedFirst:before.map(d=>d.open)};""", name='reopen')
    assert o['n'] == [3, 3] and o['fresh'] is True      # new nodes after the re-render
    assert o['closedFirst'][1:] == [False, False]
    assert o['open'] == [True, False, False]


@heavy
def test_live_panel_no_dead_link(tmp_path, base):
    v14 = _use('moment dump', 'auto', 'failed', 'failed: no-dump-after-signal · no frames', case='V14',
               dir='runs/V14-20261101T075622Z-capture/moment', href=None)
    s = _snap(base, live_evidence={'uses': [v14], 'cards': CARDS})
    d = _run(tmp_path, s, _ROWS + "return {cells:cells('live-uses'),a:find(ids['live-uses'],n=>n.tag==='a').length,"
                                  "fail:find(ids['live-uses'],n=>hasCls(n,'bad')&&n.tag==='span').map(n=>n.textContent)};")
    assert d['cells'][0][4] == 'failed: no-dump-after-signal · no frames'
    assert d['a'] == 0 and d['cells'][0][5] == '—'   # a row without an href links to nothing, in live mode too
    assert d['fail'] == ['failed']


@heavy
def test_live_panel_links_live_vs_static(tmp_path, base):
    v14 = _use('moment dump', 'auto', 'failed', 'failed: no-dump-after-signal · no frames', case='V14',
               dir='runs/V14-capture/moment')
    s = _snap(base, live_evidence={'uses': [USES[0], v14], 'cards': CARDS})
    driver = r"""
const a=find(ids['live-uses'],n=>n.tag==='a').map(n=>({href:n.href,text:n.textContent}));
const rows=find(ids['live-uses'],n=>n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td').map(r=>r.children[5].textContent);
return {a,rows};
"""
    live = _run(tmp_path, s, driver, live=True, name='live')
    assert live['a'] == [{'href': '/capture/V10-1-capture/summary.json', 'text': 'runs/V10-1-capture'}]   # link only where an href exists
    assert live['rows'] == ['runs/V10-1-capture', '—']
    static = _run(tmp_path, s, driver, live=False, name='static')
    assert static['a'] == []                                  # static page: path text only, no link
    assert static['rows'] == ['runs/V10-1-capture', '—']


@heavy
def test_skills_panel_invoked_default(tmp_path, base):
    s = _snap(base, skills_used=_skills_rows())
    driver = _ROWS + r"""
const trow=(i)=>find(ids['t-skills'],n=>n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')[i];
const fig=(row,i)=>find(trow(row).children[i],n=>n.tag==='button')[0];
const refs=()=>find(ids['t-skills'],n=>hasCls(n,'skref')).map(n=>n.textContent);
const out={heads:find(ids['t-skills'],n=>n.tag==='th').map(h=>h.textContent),cells:cells('t-skills'),before:refs()};
click(fig(0,1));out.invoked=refs();
click(fig(0,2));out.both=refs();                       // consulted opens beside invoked
click(fig(0,1));out.afterClose=refs();                 // the same figure again closes only its own list
click(fig(0,3));out.developed=refs();
out.noBtn=[find(trow(1).children[1],n=>n.tag==='button').length,find(trow(1).children[2],n=>n.tag==='button').length];
return out;
"""
    d = _run(tmp_path, s, driver)
    assert d['heads'] == ['skill', 'invoked', 'consulted', 'developed', 'agents']   # invoked is the default (first) figure
    assert d['cells'][0][:4] == ['live-capture', '3', '1', '1']
    assert d['cells'][0][4] == ('debug: invoked 2 (consulted 1, developed 0)\n'
                                'implement: invoked 0 (consulted 0, developed 1)')
    assert d['cells'][1][:4] == ['S-9', '0', '2', '0']   # separate columns: consulted is not folded into invoked
    assert d['before'] == []
    inv = ['debug 1 | Skill | live-capture', 'debug 2 | Bash | python proc_snapshot.py hang', 'main MAIN | Bash | python x.py']
    con = ['debug 1 | Read | skills/debug/live_capture/SKILL.md']
    assert d['invoked'] == inv and len(d['invoked']) == 3        # exactly refs[invoked]: agent, segment, tool, what
    assert d['both'] == inv + con
    assert d['afterClose'] == con
    assert d['developed'] == con + ['implement 3 | Edit | skills/debug/live_capture/proc_snapshot.py']
    assert d['noBtn'] == [0, 1]   # S-9: a zero figure has no toggle, a non-zero one does


@heavy
def test_skills_panel_old_snapshot_rows(tmp_path, base):
    # an older snapshot row: calls + agents[].methods, no invoked / consulted / developed / refs (RT-L14)
    old = [{'skill': 'S-1', 'calls': 4, 'agents': [{'type': 'debug', 'calls': 4, 'methods': {'Read': 3, 'grep': 1}}]}]
    s = _snap(base, skills_used=old)
    d = _run(tmp_path, s, _ROWS + "return {cells:cells('t-skills'),buttons:find(ids['t-skills'],n=>n.tag==='button').length};")
    assert d['cells'] == [['S-1', '4', '-', '-', 'debug: 4 (Read 3, grep 1)']]
    assert d['buttons'] == 0


@heavy
def test_live_panel_xe_fault_block(tmp_path, base):
    xe = {'faults': 2, 'attributed': 1, 'verdicts': ['OUT-OF-BOUNDS 244 MiB past the end of buf#3', 'older than --since']}
    le = {'uses': [_use('cap-timeout capture', 'auto', 'ok', 'ok', xe=xe, frames=[_ent('a', 1, 'spinning', 1, ['f'])]),
                   _use('moment dump', 'auto', 'ok', 'ok')], 'cards': CARDS}
    d = _run(tmp_path, _snap(base, live_evidence=le), _ROWS + """
return trs('live-uses').map(r=>r.children[4].textContent);""", name='xe')
    assert 'xe fault: 2 in journal, 1 attributed' in d[0] and 'OUT-OF-BOUNDS 244 MiB' in d[0]
    assert 'xe fault' not in d[1]
