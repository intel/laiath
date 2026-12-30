# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Perf optimization ledger (`perf.ledger`): accepted / dropped with reason / open / regression rows, read-only.

Rounds come from `perf_fixtures._rewrite_rounds` on a `build_loop` perf child; prints `PERFLEDGER <name> ok=1`.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3] / '.laiath' / 'scripts'))
import laiath_tmp  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_view  # noqa: E402


def _rd(metric, optimize, state=None, commit=None, bp=50.0, ap=None, reason=None, accepted=None, rreason=None):
    r = {'metric': metric, 'optimize': optimize, 'profiled': True, 'table': None, 'met': False,
         'user_quote': 'go', 'reason': rreason, 'at': '2026-12-05T01:10:00Z'}
    if optimize == 'run':
        r['run'] = {'state': state, 'commit': commit, 'reason': reason, 'regression_accepted': accepted,
                    'before': [{'id': metric, 'pct': bp, 'measured': bp / 4}],
                    'after': [{'id': metric, 'pct': ap, 'measured': ap / 4}] if ap is not None else None}
    return r


def _ledger(rounds):
    root = Path(laiath_tmp.mkdtemp(prefix='perfledger-'))
    child = perf_fixtures.build_loop(root, 'open')
    perf_fixtures._rewrite_rounds(child, rounds)
    sec = perf_view.build(child.parent / 'ep', child)
    return sec['ledger']


def test_ledger_accepted_row():
    (row,) = _ledger([_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b1234', 50.0, 58.0)])
    assert row['verdict'] == 'accepted' and row['reason'] is None
    assert row['commit'] == 'ea4b2b82b' and row['before_pct'] == 50.0 and row['after_pct'] == 58.0
    print('PERFLEDGER accepted ok=1')


def test_ledger_dropped_row_has_reason():
    (row,) = _ledger([_rd('decode_4k', 'run', 'not-integrated', reason='kernel_optimizer not-integrated: window rule unsupported')])
    assert row['verdict'] == 'dropped' and row['commit'] is None
    assert row['reason'] == 'kernel_optimizer not-integrated: window rule unsupported'
    assert row['after_pct'] is None and row['after_reason'] == 'kept before'
    (rv,) = _ledger([_rd('decode_4k', 'run', 'reverted', 'abc123456789', reason='regressed 3 points on decode 8k')])
    assert rv['verdict'] == 'dropped' and 'regressed 3 points' in rv['reason'] and rv['commit'] is None
    print('PERFLEDGER dropped ok=1')


def _direct(rounds, metrics, loop=None):
    rows = perf_view._rows(rounds, metrics)
    return perf_view._ledger(rounds, rows, {}, metrics, loop), rows


_CUR = [{'id': 'decode_4k', 'measured': 14.16, 'pct': 57.8, 'bound': 24.5}]


def test_ledger_now_measurement_without_after():
    rd = [_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 51.5, None)]
    rd[0]['run']['before'] = [{'id': 'decode_4k', 'pct': 51.5, 'measured': 12.6}]
    (row,), (prow,) = _direct(rd, _CUR)
    assert row['now_pct'] == 57.8 and row['now'] == 14.16
    assert row['after_pct'] is None and row['after'] is None and prow['now_pct'] == 57.8
    assert row['verdict'] == 'open' and row['reason'] == 'awaiting run-result record'
    # blocked loop state: its reason names the block
    (b,), _ = _direct(rd, _CUR, {'state': 'blocked', 'reason': 'perf case P01 not re-measured'})
    assert b['reason'] == 'loop blocked: perf case P01 not re-measured' and b['now_pct'] == 57.8
    # regression against the round's before: the epic refusal text
    rd2 = [_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 60.0, None)]
    (r2,), _ = _direct(rd2, _CUR)
    assert r2['reason'].startswith('loop blocked: optimization regressed decode_4k 60% -> 57.8%')
    assert r2['after_pct'] is None
    print('PERFLEDGER now ok=1')


def test_curve_provisional_point_for_now_pct():
    rows = [dict(n=1, metric='decode_4k', optimize='run', before_pct=51.5, after_pct=None, now_pct=57.8, gain_pct=None),
            dict(n=2, metric='decode_8k', optimize='run', before_pct=40.0, after_pct=None, now_pct=None, gain_pct=None)]
    cv = perf_view._curve(rows, [], 'decode', 5)
    (ln,) = [x for x in cv['lines'] if x['metric'] == 'decode_4k']
    pt = [p for p in ln['points'] if p['kind'] == 'round'][0]
    assert pt['provisional'] is True and pt['pct'] == 57.8 and pt['gain_pct'] is None and pt['pending'] is True
    assert [g['metric'] for g in cv['gaps']] == ['decode_8k'] and cv['gaps'][0]['pending'] is True
    print('PERFLEDGER curve-prov ok=1')


def test_ledger_no_current_measurement_keeps_old_text():
    rd = [_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b')]
    (row,), _ = _direct(rd, [])
    assert row['now_pct'] is None and row['reason'] == 'awaiting re-measure'
    assert row['after_reason'] == 'awaiting re-measure'
    print('PERFLEDGER nonow ok=1')


def test_ledger_recorded_after_unchanged_by_now():
    rd = [_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 50.0, 58.0)]
    (row,), (prow,) = _direct(rd, _CUR)
    assert row['after_pct'] == 58.0 and row['now_pct'] is None and prow['now_pct'] is None
    assert row['verdict'] == 'accepted' and row['reason'] is None
    print('PERFLEDGER recorded ok=1')


def test_ledger_open_rows():
    a, b = _ledger([_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b'), _rd('prefill_4k', 'run', 'pending')])
    assert (a['verdict'], a['after_pct']) == ('open', None)
    assert a['reason'] in ('awaiting re-measure', 'awaiting run-result record') or a['reason'].startswith('loop blocked')
    assert a['commit'] == 'ea4b2b82b' and a['before_pct'] == 50.0
    assert b['verdict'] == 'open' and b['reason'] == 'awaiting run-result' and b['n'] == 2
    print('PERFLEDGER open ok=1')


def test_ledger_regression_rows():
    acc = _ledger([_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 50.0, 47.0, accepted={'user_quote': 'ok'})])[0]
    assert acc['verdict'] == 'accepted-regression' and acc['commit'] == 'ea4b2b82b'
    pend = _ledger([_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 50.0, 47.0)])[0]
    assert pend['verdict'] == 'open' and 'regression' in pend['reason']
    print('PERFLEDGER regression ok=1')


def test_ledger_declined_and_empty():
    (d,) = _ledger([_rd('decode_4k', 'declined', rreason='target already met')])
    assert d['verdict'] == 'declined' and d['reason'] == 'target already met' and d['target'] is None
    assert _ledger([]) == []
    print('PERFLEDGER declined ok=1')


def test_ledger_locates_remote_nested_run():
    """A run pulled back from a remote box nests as .runs/<id>/remote/<id>/; the contract kernel is meta.kernel.name."""
    import json
    root = Path(laiath_tmp.mkdtemp(prefix='perfledger-'))
    child = perf_fixtures.build_loop(root, 'open')
    perf_fixtures._rewrite_rounds(child, [_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 50.0)])
    perf_fixtures.ko_run(root, perf_fixtures.TASK, 'r-nest', 'x', [], local=False)
    lp = root / '.laiath' / 'tmp' / perf_fixtures.TASK / 'kernel_optimizer_launch_args.json'
    doc = json.loads(lp.read_text(encoding='utf-8'))
    doc['args']['input_contract'] = {'meta': {'kernel': {'name': 'sdp_hd128_relbias_sink_decode'}}}
    doc['args']['exec_target'] = {'ssh_host': 'box1'}
    lp.write_text(json.dumps(doc), encoding='utf-8')
    nested = root / 'ko' / 'workflow' / '.runs' / 'r-nest' / 'remote' / 'r-nest'
    for n in (perf_fixtures.ko_base(0.5), perf_fixtures.ko_node(1, ms=0.1, speedup=5.0)):
        perf_fixtures._w(nested / 'memory' / f"node_{n['node_id']}.json", n)
    sec = perf_view.build(child.parent / 'ep', child)
    (row,) = sec['ledger']
    assert row['target'] == 'sdp_hd128_relbias_sink_decode' and row['kernel_speedup'] == 5.0, row
    print('PERFLEDGER nested ok=1')


def _mk(metric, at, result_at, before, after, commit='ea4b2b82b1234', accepted=None, decision=None):
    r = _rd(metric, 'run', 'integrated', commit, 50.0, 58.0, accepted=accepted)
    r['at'], r['decision'] = at, decision
    r['run'].update(result_at=result_at, before=before, after=after)
    return r


def _pts(a, b, c, d):
    return [{'id': i, 'pct': p, 'measured': p / 4} for i, p in
            (('decode_4k', a), ('prefill_4k', b), ('decode_8k', c), ('prefill_8k', d))]


def test_ledger_ko_run_linked_by_time_window():
    import calendar
    t = calendar.timegm((2026, 12, 11, 3, 0, 0))
    rd = [_mk('decode_4k', '2026-12-11T01:04:10Z', '2026-12-11T06:47:24Z', _pts(51.5, 5.4, 47.5, 5.4), _pts(57.8, 5.5, 58.0, 5.3)),
          _mk('prefill_4k', '2026-12-11T09:53:44Z', '2026-12-11T10:21:03Z', _pts(57.8, 5.5, 58.0, 5.3), _pts(57.5, 32.9, 56.3, 32.8))]
    kern = {'runs': [{'run_id': 'r1', 'kernel': 'sdp_k', 'round': None, 'speedup': 5.27, 'mtime': t}]}
    rows = perf_view._rows(rd, [])
    a, b = perf_view._ledger(rd, rows, kern, [], None)
    assert a['category'] == 'kernel tune' and a['target'] == 'sdp_k' and a['kernel_speedup'] == 5.27
    assert b['category'] == 'code change' and b['target'] is None
    assert a['delta_pp'] == 6.3 and a['tok_s']['before'] == 51.5 / 4
    print('PERFLEDGER ko-window ok=1')


def test_ledger_regression_accepted_by_decision_and_side_points():
    rd = [_mk('prefill_4k', '2026-12-11T09:53:44Z', '2026-12-11T10:21:03Z', _pts(57.8, 5.5, 58.0, 5.3),
              _pts(57.5, 32.9, 56.3, 32.8), accepted={'decision': 'd-keep'}, decision='d-x'),
          _mk('decode_4k', '2026-12-11T11:00:00Z', None, _pts(57.8, 5.5, 58.0, 5.3), _pts(57.9, 5.5, 58.0, 5.3),
              accepted={'user_quote': 'keep it'})]
    rows = perf_view._rows(rd, [])
    a, b = perf_view._ledger(rd, rows, {}, [], None)
    assert a['verdict'] == 'accepted-regression' and a['accepted_by'] == 'd-keep'
    assert a['reason'] == 'regression on decode_4k, decode_8k accepted (d-keep)'
    assert {s['id']: s['delta_pp'] for s in a['side']} == {'decode_4k': -0.3, 'decode_8k': -1.7, 'prefill_8k': 27.5}
    assert b['accepted_by'] == 'user: "keep it"' and b['decision'] == 'user: "go"'
    print('PERFLEDGER accepted-by ok=1')


def test_ledger_code_change_how_from_commit_subject(monkeypatch):
    monkeypatch.setattr(perf_view, '_git_subject', lambda root, sha: ('perf(x): route rms_rows', None) if sha else (None, 'no commit recorded'))
    (row,) = _direct([_rd('decode_8k', 'run', 'integrated', '1128e3662aaaa', 50.0, 58.0)], [])[0]
    assert row['category'] == 'code change' and row['how'] == 'perf(x): route rms_rows' and row['how_reason'] is None
    monkeypatch.undo()
    (r2,) = _direct([_rd('decode_8k', 'run', 'integrated', '1128e3662aaaa', 50.0, 58.0)], [])[0]
    assert r2['how'] is None and r2['how_reason'] == 'no repo root'
    print('PERFLEDGER how ok=1')


def test_ledger_alternatives_from_decision_record():
    import json
    root = Path(laiath_tmp.mkdtemp(prefix='perfledger-'))
    lp = root / '.laiath' / '.option-pipeline' / 'ledger.jsonl'
    lp.parent.mkdir(parents=True)
    rec = {'decision': {'id': 'd-a', 'chosen': 'x', 'alternatives': [{'id': 'x', 'summary': 'do x'}, {'id': 'y', 'summary': 'do y'}]}}
    lp.write_text(json.dumps(rec) + '\n', encoding='utf-8')
    rd = [_rd('decode_4k', 'run', 'integrated', None, 50.0, 58.0)]
    rd[0]['decision'] = 'd-a'
    rows = perf_view._rows(rd, [])
    (row,) = perf_view._ledger(rd, rows, {}, [], None, root)
    assert row['alternatives'] == [{'id': 'x', 'summary': 'do x', 'chosen': True}, {'id': 'y', 'summary': 'do y', 'chosen': False}]
    rd[0]['decision'] = 'd-missing'
    (r2,) = perf_view._ledger(rd, rows, {}, [], None, root)
    assert r2['alternatives'] == [] and 'not in the decision ledger' in r2['alternatives_reason']
    print('PERFLEDGER alternatives ok=1')


def test_ledger_accepted_regression_reason_from_decision():
    """Any round whose regression_accepted names a decision carries that decision's reason; a bare one says so."""
    import json
    root = Path(laiath_tmp.mkdtemp(prefix='perfledger-'))
    lp = root / '.laiath' / '.option-pipeline' / 'ledger.jsonl'
    lp.parent.mkdir(parents=True)
    recs = [{'decision': {'id': 'd-tier', 'subject': 'keep R9?', 'reason': 'top', 'tier': {'reason': 'A/B CIs contain 0'}}},
            {'decision': {'id': 'd-top', 'subject': 'keep R8?', 'reason': 'variance per ABBA'}},
            {'decision': {'id': 'd-subj', 'subject': 'keep R7 as variance'}},
            {'decision': {'id': 'd-bare', 'subject': ' ', 'tier': {'level': 'T0'}}}]
    lp.write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
    reg = (_pts(57.8, 5.5, 58.0, 5.3), _pts(57.5, 5.4, 56.3, 5.3))
    rd = [_mk('decode_4k', '2026-12-11T0%d:00:00Z' % i, None, *reg, accepted={'decision': d})
          for i, d in enumerate(('d-tier', 'd-top', 'd-subj', 'd-bare', 'd-gone'))]
    rd.append(_mk('decode_4k', '2026-12-11T07:00:00Z', None, *reg, accepted={'user_quote': 'keep it'}))
    rd.append(_mk('decode_4k', '2026-12-11T08:00:00Z', None, _pts(50.0, 5.5, 58.0, 5.3), _pts(58.0, 5.5, 58.0, 5.3),
                  accepted={'decision': 'd-tier'}))
    rd[-1]['run']['after'] = None
    rows = perf_view._rows(rd, [])
    out = perf_view._ledger(rd, rows, {}, [], None, root)
    assert [r['accepted_reason'] for r in out[:5]] == [
        'A/B CIs contain 0', 'variance per ABBA', 'keep R7 as variance', 'no reason recorded in d-bare',
        'no reason recorded in d-gone (d-gone not in the decision ledger)']
    assert all(r['verdict'] == 'accepted-regression' for r in out[:6])
    assert out[0]['reason'] == 'regression on decode_4k, prefill_4k, decode_8k accepted (d-tier)'
    assert out[5]['accepted_reason'] is None and out[5]['accepted_by'] == 'user: "keep it"'
    assert out[6]['verdict'] == 'open' and out[6]['accepted_reason'] is None
    (nr,) = perf_view._ledger(rd[:1], rows[:1], {}, [], None, None)
    assert nr['accepted_reason'] == 'no reason recorded in d-tier (no repo root)'
    # cache follows the file: a rewritten ledger is re-read
    lp.write_text(json.dumps({'decision': {'id': 'd-gone', 'tier': {'reason': 'now recorded'}}}) + '\n', encoding='utf-8')
    os_t = lp.stat().st_mtime_ns
    import os
    os.utime(lp, ns=(os_t + 10**9, os_t + 10**9))
    assert perf_view._accepted_reason(root, 'd-gone') == 'now recorded'
    print('PERFLEDGER accepted-reason ok=1')


def test_curve_every_point_every_round_with_targeted_flag():
    rd = [_mk('decode_4k', '2026-12-11T01:00:00Z', '2026-12-11T02:00:00Z', _pts(51.5, 5.4, 47.5, 5.4), _pts(57.8, 5.5, 58.0, 5.3)),
          _mk('decode_8k', '2026-12-11T03:00:00Z', '2026-12-11T04:00:00Z', _pts(57.8, 5.5, 58.0, 5.3), _pts(57.5, 5.5, 63.0, 5.3)),
          _mk('decode_4k', '2026-12-11T05:00:00Z', None, _pts(57.5, 5.5, 63.0, 5.3), None)]
    rd[2]['run']['after'] = None
    cur = [{'id': 'decode_4k', 'measured': 1, 'pct': 68.8, 'bound': 24.5, 'phase': 'decode'},
           {'id': 'decode_8k', 'measured': 1, 'pct': 67.8, 'bound': 24.5, 'phase': 'decode'}]
    rows = perf_view._rows(rd, cur)
    cv = perf_view._curve(rows, cur, 'decode', 5)
    ln = {x['metric']: x['points'] for x in cv['lines']}
    assert [p['x'] for p in ln['decode_4k']] == [0, 1, 2, 3] and [p['x'] for p in ln['decode_8k']] == [0, 1, 2, 3]
    assert ln['decode_8k'][1]['targeted'] is False and ln['decode_8k'][2]['targeted'] is True
    assert ln['decode_4k'][1]['targeted'] is True and ln['decode_8k'][0]['pct'] == 47.5
    assert ln['decode_8k'][3]['pct'] == 67.8 and ln['decode_8k'][3]['provisional'] is True
    print('PERFLEDGER curve-all ok=1')


_PAGE_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8'),led=JSON.parse(process.argv[2]);
function fn(name){const i=html.indexOf('function '+name+'(');if(i<0)throw new Error('no '+name);
 let d=0,j=html.indexOf('{',i);for(;j<html.length;j++){if(html[j]==='{')d++;else if(html[j]==='}'&&--d===0)break;}
 return html.slice(i,j+1);}
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';this.title='';this.parentNode=null;}
 appendChild(c){c.parentNode=this;this.children.push(c);return c;} setAttribute(k,v){this.attrs[k]=String(v);}
 get firstChild(){return this.children[0]||null;}
 set textContent(v){this._t=String(v);this.children=[];} get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const js=['el','val','pfN','pfWhyAcc','pfWhyAccInto','pfWhyBlock','pfKoMark','pfOptimizations','pfLedger'].map(fn).join('\n');
const ctx={document:{createElement:t=>new N(t),createTextNode:t=>{const n=new N('#');n._t=t;return n;}},String,Number,Math,Object,Array,Date,skewMs:0};
vm.runInNewContext(js+'\nthis.opt=pfOptimizations;this.led=pfLedger;',ctx);
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const out={};
for(const [k,f] of [['opt',ctx.opt],['led',ctx.led]]){const box=f({ledger:led,metrics:[]});const why=[];
 walk(box,n=>{if(/po-accwhy/.test(n.className)||(n.tag==='td'&&/^why: /.test(n._t)))why.push({text:n.textContent,
  lines:[n._t||(n.children[0]&&n.children[0].textContent)||''].concat(n.children.filter(c=>c.tag==='div').map(c=>c.textContent)),title:n.title});});
 out[k]=why;}
console.log(JSON.stringify(out));
"""


def test_page_shows_whole_accepted_reason_one_part_per_line():
    """Optimizations verdict cell and ledger why row: the whole accepted_reason, never cut; '; ' parts on their own lines."""
    import json
    import shutil
    import subprocess
    node = shutil.which('node')
    assert node, 'node not on PATH'
    page = HERE.parent / 'scripts' / 'static' / 'index.html'
    long_list = ('debug-graph-7 exp-1 ABBA A/B: all B-A CIs contain 0 (p 0.30-0.77); parent reads ~34% prefill_4k too; '
                 'R5 kernel is m==1 only, so prefill is not on its path; keep as variance per decision record')
    one = 'single reason with no list separator ' + 'and a long tail of words ' * 12
    base = {'metric': 'decode_4k', 'category': 'kernel tune', 'verdict': 'accepted-regression', 'n': 5,
            'reason': 'regression on prefill_4k accepted (d-x)', 'before_pct': 50.0, 'after_pct': 49.0}
    led = [dict(base, accepted_reason=long_list), dict(base, n=6, accepted_reason=one),
           dict(base, n=7, verdict='accepted', reason='kept', accepted_reason=None)]
    r = subprocess.run([node, '-e', _PAGE_STUB, str(page), json.dumps(led)], capture_output=True, text=True,
                       encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    parts = ['debug-graph-7 exp-1 ABBA A/B: all B-A CIs contain 0 (p 0.30-0.77);', 'parent reads ~34% prefill_4k too;',
             'R5 kernel is m==1 only, so prefill is not on its path;', 'keep as variance per decision record']
    opt, lg = out['opt'], out['led']
    assert len(opt) == 2, opt
    assert opt[0]['lines'] == ['because: ' + parts[0]] + parts[1:], opt[0]
    assert opt[1]['lines'] == ['because: ' + one.strip()] and '…' not in opt[1]['text'], opt[1]
    assert len(lg) == 3, lg
    assert lg[0]['lines'] == ['why: regression on prefill_4k accepted (d-x)'] + parts[1:], lg[0]
    # stub textContent joins nodes with no separator; the real page puts each later part on its own line
    assert lg[0]['text'] == 'why: regression on prefill_4k accepted (d-x) — because: ' + ''.join(parts), lg[0]
    assert lg[1]['text'].endswith('because: ' + one.strip()) and len(lg[1]['lines']) == 1, lg[1]
    assert lg[2]['text'] == 'why: kept' and lg[2]['lines'] == ['why: kept'], lg[2]
    print('PERFLEDGER page-accwhy ok=1')


_WHY = {'class': 'noise', 'provenance': 'backfilled 2026-12-12',
        'evidence': [{'text': 'Old and new builds run alternately: no measurable difference', 'src': 'debug-graph-7 exp-1'},
                     {'text': 'The changed kernel runs only for one token at a time', 'src': 'd-s1p-r5-accept-regression'}]}


def test_ledger_why_class_lost_gained_and_free_text_fallback():
    """accepted_why: class label, lost/gained computed from the round numbers, backfilled flag; no why or a bad class -> None."""
    before = _pts(66.9, 40.0, 59.5, 40.6)
    after = _pts(68.5, 34.0, 59.4, 39.4)
    rd = [_mk('decode_4k', '2026-12-11T01:00:00Z', None, before, after, accepted={'decision': 'd-x', 'why': _WHY}),
          _mk('decode_4k', '2026-12-11T02:00:00Z', None, before, after, accepted={'decision': 'd-x'}),
          _mk('decode_4k', '2026-12-11T03:00:00Z', None, before, after,
              accepted={'decision': 'd-x', 'why': dict(_WHY, **{'class': 'bogus'})}),
          _mk('decode_4k', '2026-12-11T04:00:00Z', None, before, after,
              accepted={'decision': 'd-x', 'why': dict(_WHY, **{'class': 'off-path', 'provenance': 'recorded'})})]
    out = perf_view._ledger(rd, perf_view._rows(rd, []), {}, [], None, None)
    w = out[0]['accepted_why']
    assert w['cls'] == 'noise' and w['label'] == 'noise' and w['backfilled'] is True
    assert [(x['id'], x['delta_pp']) for x in w['lost']] == [('prefill_4k', -6.0), ('decode_8k', -0.1), ('prefill_8k', -1.2)], w  # decode_8k is within the cut-off
    assert w['gained'] == [{'id': 'decode_4k', 'delta_pp': 1.6}], w
    assert [e['src'] for e in w['evidence']] == ['debug-graph-7 exp-1', 'd-s1p-r5-accept-regression']
    assert out[1]['accepted_why'] is None and out[1]['accepted_reason']
    assert out[2]['accepted_why'] is None
    assert out[3]['accepted_why']['label'] == 'not on changed path' and out[3]['accepted_why']['backfilled'] is False


def test_page_renders_why_block_and_free_text_fallback():
    import json
    import shutil
    import subprocess
    node = shutil.which('node')
    assert node, 'node not on PATH'
    page = HERE.parent / 'scripts' / 'static' / 'index.html'
    why = {'cls': 'noise', 'label': 'noise', 'backfilled': True,
           'lost': [{'id': 'prefill_4k', 'delta_pp': -6.0}], 'gained': [{'id': 'decode_4k', 'delta_pp': 1.6}],
           'evidence': [{'text': 'No measurable difference', 'src': 'debug-graph-7 exp-1'}, {'text': 'Not on path', 'src': ''}]}
    base = {'metric': 'decode_4k', 'category': 'kernel tune', 'verdict': 'accepted-regression', 'n': 5,
            'reason': 'regression on prefill_4k accepted (d-x)', 'before_pct': 50.0, 'after_pct': 49.0}
    led = [dict(base, accepted_reason='free text', accepted_why=why), dict(base, n=6, accepted_reason='free text')]
    r = subprocess.run([node, '-e', _PAGE_STUB, str(page), json.dumps(led)], capture_output=True, text=True,
                       encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    t0 = out['opt'][0]['text']
    assert t0 == ('noisebackfilledlost: prefill 4k −6.0pp · gained: decode 4k +1.6pp'
                  'No measurable difference [debug-graph-7 exp-1]Not on path'), t0
    assert out['opt'][1]['lines'] == ['because: free text']
    assert 'lost: prefill 4k' in out['led'][0]['text'] and 'because' not in out['led'][0]['text']
    assert out['led'][1]['text'].endswith('because: free text')
    print('PERFLEDGER page-why ok=1')


# ---- WP-ACCEPT-WHY-2b: one lost rule (C2), A/B coverage mark (C1/C3) --------------------------------------------------
_C2_FIX = [(57.8, 57.5, 'within'), (58.0, 57.5, 'beyond'), (64.2, 63.7, 'beyond'), (40.0, 39.6, 'within'),
           (68.5, 69.0, 'gained'), (60.0, None, 'no pct')]
_AB = [{'id': 'prefill_4k', 'lo_pct': -14.82, 'hi_pct': 5.97, 'a_req_median': 341.308, 'a_run_median': 346.592, 'unit': 'tok/s'},
       {'id': 'prefill_8k', 'lo_pct': -6.29, 'hi_pct': 10.45, 'a_req_median': 349.845, 'a_run_median': 339.275, 'unit': 'tok/s'},
       {'id': 'decode_8k', 'lo_pct': -16.90, 'hi_pct': 10.41, 'a_req_median': 11.2726, 'a_run_median': 10.858, 'unit': 'tok/s'}]


def _why_of(before, after, cls='noise', ab=None, hist=None, state='integrated'):
    why = dict(_WHY, **{'class': cls})
    if ab is not None:
        why['ab'] = ab
    acc = {'decision': 'd-x', 'why': why}
    if hist:
        acc['why_history'] = hist
    r = _mk('decode_4k', '2026-12-11T01:00:00Z', None, before, after, accepted=acc)
    if state != 'integrated':
        r['run']['state'] = state
    return perf_view._ledger([r], perf_view._rows([r], []), {}, [], None, None)[0]


def _epic_mod():
    import importlib.util
    p = HERE.parents[3] / '.laiath' / 'scripts' / 'epic.py'
    spec = importlib.util.spec_from_file_location('epic_why_by_path', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_why_lost_c2_fix_table_matches_epic():
    epic = _epic_mod()
    assert perf_view.LOST_PP == epic.WHY_LOST_PP == 0.5
    for bp, ap, kind in _C2_FIX:
        before = [{'id': 'decode_4k', 'pct': 50.0, 'measured': 12.0}, {'id': 'decode_8k', 'pct': bp, 'measured': 10.0}]
        after = [{'id': 'decode_4k', 'pct': 50.0, 'measured': 12.0},
                 {'id': 'decode_8k', **({'pct': ap} if ap is not None else {}), 'measured': 10.0}]
        w = _why_of(before, after, cls='off-path')['accepted_why']
        lost = {x['id']: x for x in w['lost']}
        beyond = {k for k, x in lost.items() if not x['within']}
        assert ('decode_8k' in beyond) == (kind == 'beyond'), (bp, ap, w)
        assert ('decode_8k' in lost and lost['decode_8k']['within']) == (kind == 'within'), (bp, ap, w)
        assert ('decode_8k' in {x['id'] for x in w['gained']}) == (kind == 'gained'), (bp, ap, w)
        assert ('decode_8k' in w['no_pct']) == (kind == 'no pct') and not (kind == 'no pct' and 'decode_8k' in lost)
        assert ('decode_8k' in set(epic.why_lost(before, after))) == (kind == 'beyond'), (bp, ap)
    print('PERFLEDGER why-lost-c2 ok=1')


def test_why_ab_coverage_live_round5_and_cases():
    before, after = _pts(66.9, 40.0, 64.2, 40.6), _pts(66.9, 34.0, 59.5, 39.4)
    for b, a in zip(before, after):
        b['measured'], a['measured'] = b['pct'] * 0.3, a['pct'] * 0.3
    w = _why_of(before, after, ab=_AB)['accepted_why']
    lost = {x['id']: x for x in w['lost']}
    assert lost['prefill_4k']['ab_covers'] is False and lost['prefill_4k']['ab_edge'] is True, lost['prefill_4k']
    assert lost['prefill_8k']['ab_covers'] is True and lost['prefill_8k']['ab_edge'] is False, lost['prefill_8k']
    assert lost['decode_8k']['ab_covers'] is True, lost['decode_8k']
    assert lost['prefill_4k']['ab_run_median'] == 346.592 and lost['prefill_4k']['before_measured'] == 12.0
    # noise without ab: ab_missing on lost-beyond only; a within point gets no mark
    b2, a2 = _pts(66.9, 40.0, 64.2, 40.6), _pts(66.9, 34.0, 64.0, 40.6)
    lost = {x['id']: x for x in _why_of(b2, a2)['accepted_why']['lost']}
    assert lost['prefill_4k'].get('ab_missing') is True and lost['decode_8k']['within'] is True
    assert 'ab_missing' not in lost['decode_8k'] and 'ab_covers' not in lost['decode_8k']
    # non-noise class: no mark at all
    w = _why_of(b2, a2, cls='off-path', ab=_AB)['accepted_why']
    assert all('ab_covers' not in x and 'ab_missing' not in x for x in w['lost'])
    # legacy row with hi < 0
    leg = [dict(_AB[0], lo_pct=-20.0, hi_pct=-1.0)]
    x = {x['id']: x for x in _why_of(b2, a2, ab=leg)['accepted_why']['lost']}['prefill_4k']
    assert x.get('ab_loss') is True and 'ab_covers' not in x, x
    # why only on an accepted-regression round; history surfaced
    assert _why_of(b2, a2, state='reverted')['accepted_why'] is None
    w = _why_of(b2, a2, hist=[{'class': 'noise', 'superseded_by': 'd-new'}, {'class': 'noise', 'superseded_by': 'd-newer'}])['accepted_why']
    assert w['history_n'] == 2 and w['superseded_by'] == 'd-newer', w
    print('PERFLEDGER why-ab ok=1')


_SIDE_STUB = r"""
{const cl={amber:[],dim:[]},side=[],box=ctx.opt({ledger:led,metrics:[],lost_pp:0.5});
 walk(box,n=>{if(/pf-whyab/.test(n.className)){const nm=n.textContent.split(':')[0];(/amber/.test(n.className)?cl.amber:cl.dim).push(nm);}
  if(/^po-(dn|sub)$/.test(n.className)&&/^(decode|prefill) \d+k [+−]/.test(n._t))side.push(n.className);});
 out.classes=cl;out.side=side;console.log(JSON.stringify(out));}
"""


def test_page_renders_ab_mark_edge_within_and_side_column():
    import json
    import shutil
    import subprocess
    node = shutil.which('node')
    assert node, 'node not on PATH'
    page = HERE.parent / 'scripts' / 'static' / 'index.html'
    why = {'cls': 'noise', 'label': 'noise', 'backfilled': False, 'history_n': 2, 'superseded_by': 'd-new', 'no_pct': ['decode_8k'],
           'lost': [{'id': 'prefill_4k', 'delta_pp': -6.0, 'within': False, 'ab_lo': -14.82, 'ab_hi': 5.97, 'rel': -15.0,
                     'ab_covers': False, 'ab_edge': True, 'ab_run_median': 346.592, 'before_measured': 12.0, 'ab_unit': 'tok/s'},
                    {'id': 'prefill_8k', 'delta_pp': -1.2, 'within': False, 'ab_lo': -6.29, 'ab_hi': 10.45, 'rel': -3.0,
                     'ab_covers': True, 'ab_edge': False},
                    {'id': 'decode_4k', 'delta_pp': -0.5, 'within': False, 'ab_missing': True},
                    {'id': 'decode_8k', 'delta_pp': -0.3, 'within': True}],
           'gained': [], 'evidence': [{'text': 'No measurable difference', 'src': 'x exp-1'}]}
    side = [{'id': 'decode_8k', 'delta_pp': -0.5}, {'id': 'prefill_8k', 'delta_pp': -0.3}]
    base = {'metric': 'decode_4k', 'category': 'kernel tune', 'verdict': 'accepted-regression', 'n': 5, 'side': side,
            'reason': 'regression accepted (d-x)', 'before_pct': 50.0, 'after_pct': 49.0}
    led = [dict(base, accepted_reason='free text', accepted_why=why)]
    r = subprocess.run([node, '-e', _PAGE_STUB.replace('console.log(JSON.stringify(out));', '') + _SIDE_STUB, str(page),
                        json.dumps(led)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    t0 = out['opt'][0]['text']
    assert 'decode 8k −0.3pp (within 0.5)' in t0 and 'no pct: decode 8k' in t0, t0
    assert 'prefill 4k: A/B excludes this loss (A/B -14.8..6.0%) (edge: rel -15.0% vs A/B low -14.8%)' in t0, t0
    assert 'A/B at 346.6 vs round 12.0 tok/s' in t0, t0
    assert 'prefill 8k: A/B cannot exclude the loss (A/B -6.3..10.4%)' in t0 and 'decode 4k: A/B interval not recorded' in t0, t0
    assert 'decode 8k: A/B' not in t0 and 'reason revised 2x (d-new)' in t0, t0
    assert out['classes'] == {'amber': ['prefill 8k'], 'dim': ['prefill 4k', 'decode 4k']}, out['classes']
    assert out['side'] == ['po-dn', 'po-sub'], out['side']     # -0.5 is in the side list (<= -lost_pp)
    print('PERFLEDGER page-ab ok=1')


def test_ledger_unmeasured_point_is_not_a_now_fallback():
    """I12 U3 (C-UNMEASURED consumer): an unmeasured after point is shown as such and never filled from `now`."""
    rd = [_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 50.0, None)]
    rd[0]['run']['after'] = [{'id': 'decode_4k', 'measured': None, 'pct': None, 'unmeasured': 'no run of P01 in this round'},
                             {'id': 'prefill_4k', 'measured': None, 'pct': None, 'unmeasured': 'prefill not run here'}]
    rd[0]['run']['before'].append({'id': 'prefill_4k', 'pct': 60.0, 'measured': 540.0})
    (row,), (prow,) = _direct(rd, _CUR)
    assert row['after_pct'] is None and row['now_pct'] is None and prow['now_pct'] is None   # no `now` fallback
    assert row['after_reason'] == 'unmeasured: no run of P01 in this round'
    assert row['verdict'] != 'open'
    (ent,) = [s for s in row['side'] if s['id'] == 'prefill_4k']
    assert ent['unmeasured'] == 'prefill not run here' and ent['delta_pp'] is None and ent['after_pct'] is None
    # a measured point keeps today's output: no unmeasured key, delta computed
    rd2 = [_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 50.0, 58.0)]
    (m,), _ = _direct(rd2, _CUR)
    assert m['after_pct'] == 58.0 and m['verdict'] == 'accepted' and not str(m['after_reason'] or '').startswith('unmeasured')
    assert all('unmeasured' not in s for s in m['side'])
    # before unmeasured + after measured: before_unmeasured, not unmeasured; delta stays None
    rd3 = [_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 50.0, 58.0)]
    rd3[0]['run']['before'].append({'id': 'prefill_4k', 'pct': None, 'measured': None, 'unmeasured': 'no baseline run'})
    rd3[0]['run']['after'].append({'id': 'prefill_4k', 'pct': 73.1, 'measured': 700.0})
    (r3,), _ = _direct(rd3, _CUR)
    (e3,) = [s for s in r3['side'] if s['id'] == 'prefill_4k']
    assert 'unmeasured' not in e3 and e3['before_unmeasured'] == 'no baseline run'
    assert e3['after_pct'] == 73.1 and e3['delta_pp'] is None
    # before unmeasured + no after point: unmeasured kept
    rd4 = [_rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 50.0, 58.0)]
    rd4[0]['run']['before'].append({'id': 'prefill_4k', 'pct': None, 'measured': None, 'unmeasured': 'no baseline run'})
    (r4,), _ = _direct(rd4, _CUR)
    (e4,) = [s for s in r4['side'] if s['id'] == 'prefill_4k']
    assert e4['unmeasured'] == 'no baseline run' and 'before_unmeasured' not in e4
    html = (Path(__file__).resolve().parents[1] / 'scripts' / 'static' / 'index.html').read_text(encoding='utf-8')
    assert 'p.before_unmeasured' in html and 'before unmeasured: ' in html
    print('PERFLEDGER unmeasured ok=1')


# ---- I13 / I14: In progress section and perf workflow progress (plan.md section 26) ----
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402

IDS = ['decode_4k', 'prefill_4k', 'decode_8k', 'prefill_8k']
LO, A1, A2, A3 = 'cb6645625', 'f6b28d671', '2ce43f68d', '3a67b69a1'
BASE = {'decode_4k': 68.5, 'prefill_4k': 34.0, 'decode_8k': 72.0, 'prefill_8k': 55.0}
NOW = {'decode_4k': 70.9, 'prefill_4k': 49.1, 'decode_8k': 73.1, 'prefill_8k': 57.4}


def _pt(mid, pct):
    return {'id': mid, 'pct': pct, 'measured': pct}


def _rounds_open():
    r5 = {'metric': 'prefill_4k', 'optimize': 'run', 'profiled': True, 'met': False, 'at': '2026-12-11T01:00:00Z',
          'run': {'state': 'integrated', 'commit': 'c500aaaaa', 'before': [_pt(k, v - 5) for k, v in BASE.items()],
                  'after': [_pt(k, v) for k, v in BASE.items()]}}
    r6 = {'metric': 'decode_4k', 'optimize': 'run', 'profiled': True, 'met': False, 'at': '2026-12-12T01:00:00Z',
          'decision': 'd-r6', 'reason': 'round 6 reason',
          'run': {'state': 'integrated', 'commit': LO, 'before': [_pt(k, v) for k, v in BASE.items()], 'after': None}}
    return [r5, r6]


def _rec(case, commit, vals, outcome='PASS', ts='2026-12-12T02:00:00', base=100.0, **extra):
    r = {'case': case, 'outcome': outcome, 'commit': commit, 'timestamp': ts, 'artifact': f'runs\\{case}-{ts[-8:]}.log',
         'perf': [{'metric': f'roofline.{k}', 'value': v, 'base': base} for k, v in vals.items()]}
    r.update(extra)
    return r


def _fx(records, rounds=None):
    root = Path(laiath_tmp.mkdtemp(prefix='perfinprog-'))
    td = root / 'task'
    td.mkdir()
    (td / 'perf-targets.yaml').write_text(json.dumps({'metrics': [{'id': i, 'bound': 100.0, 'min': 60.0} for i in IDS]}),
                                          encoding='utf-8')
    (td / 'validation-runs.jsonl').write_text('\n'.join(json.dumps(r) for r in records) + '\n', encoding='utf-8')
    lp = root / '.laiath' / '.option-pipeline' / 'ledger.jsonl'
    lp.parent.mkdir(parents=True)
    lp.write_text(json.dumps({'decision': {'id': 'd-r6', 'subject': 'Run the small Q8 kernel'}}) + '\n', encoding='utf-8')
    return root, td, rounds or _rounds_open()


def _metrics(now=None):
    return [{'id': k, 'pct': (now or NOW)[k], 'case': 'V21'} for k in IDS]


def _git(monkeypatch, rev=(A1, A2, A3)):
    log = {A1: 'perf(inkling2): prefill MoE NVFP4 chunked GEMM', A2: 'test(kernels): R2R', A3: 'fix(s1-perf): NUMDRIFT'}

    def fake(root, args, **kw):
        if args[0] == 'rev-parse':
            return ['d' * 40]
        if args[0] == 'rev-list':
            return list(rev)
        return [f'{s}\t{log[s]}' for s in rev]
    monkeypatch.setattr(perf_view, '_git_lines', fake)


def _ip(root, td, rounds, metrics, loop=None, workflow=None):
    rows = perf_view._rows(rounds, metrics)
    steps = perf_view._steps({'x': 1}, metrics, rows, 'open')
    return perf_view._inprogress(td, root, rounds, rows, metrics, loop or {'current': 'prefill_4k'}, steps, workflow)


def _closure(ch):
    for mid in IDS:
        s = sum(r['points'][mid]['delta_pp'] for r in ch['rows'] if mid in r['points'])
        assert abs(ch['baseline'][mid]['pct'] + s + ch['remainder'][mid] - ch['now'][mid]) < 0.05, mid
        if abs(ch['remainder'][mid]) >= 0.05:
            assert ch['remainder_reason'].get(mid), mid


def _records_main():
    return [_rec('V21', LO, {'decode_4k': 72.3, 'prefill_4k': 36.7}, ts='2026-12-12T02:00:00'),
            _rec('V22', LO, dict(BASE), outcome='INCONCLUSIVE', ts='2026-12-12T02:05:00'),
            _rec('V21', A2, NOW, ts='2026-12-12T03:00:00', sync_commit='sync0369c', remote_commit='sync0369c')]


def test_inprogress_open_round_chain(monkeypatch):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    ip = _ip(root, td, rounds, _metrics())
    o = ip['open_round']
    assert o['n'] == 2 and o['metric'] == 'decode_4k' and o['idea'] == 'round 6 reason' and o['decision'] == 'd-r6'
    assert 'Re-measure' in o['step'] and o['verified'] is False
    assert 'decode_8k' in o['verified_reason'] and 'prefill_8k' in o['verified_reason'] and LO[:9] in o['verified_reason']
    assert o['latest']['index'] == 0 and o['latest']['points']['decode_4k']['to'] == 72.3
    ch = ip['chain']
    assert ch['baseline']['decode_4k'] == {'pct': 68.5, 'label': 'R2 before'}
    r6, sy = ch['rows']
    assert r6['label'] == 'R2' and r6['commits'] == [] and r6['points']['decode_4k']['delta_pp'] == 3.8
    assert 'decode_8k' not in r6['points']
    assert sy['sync'] == 'sync0369c' and [c['sha'] for c in sy['commits']] == [A1, A2]
    assert sy['points']['prefill_4k']['delta_pp'] == 12.4 and sy['points']['prefill_4k']['since'] is None
    assert sy['points']['decode_8k']['since'] == 'R2 before'          # previous row did not measure it: since the baseline
    assert [c['sha'] for c in ch['untested']] == [A3]
    _closure(ch)
    print('PERFLEDGER inprogress-chain ok=1')


def test_chain_same_as(monkeypatch):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    r6 = dict(rounds[1])
    r6['run'] = dict(r6['run'], after=[dict(_pt('decode_4k', 70.9), run_log='V21-03:00:00.log')])
    rounds = [rounds[0], r6]
    ch = _ip(root, td, rounds, _metrics())['chain']
    assert [r.get('same_as') for r in ch['rows']] == [None, 'R2 after']
    _closure(ch)
    ip = _ip(root, td, rounds, _metrics())
    txt = [n['text'] for n in _render('pfChain', {'inprogress': ip, 'metrics': _metrics()})
           if n['tag'] == 'td' and 'perf-chain' in n['anc'] and n['text'].startswith('= R2 after')]
    assert txt and ' @' in txt[0] and '(sync sync0369c)' in txt[0], txt
    r6b = dict(r6, run=dict(r6['run'], after=[dict(_pt('decode_4k', 70.9), run_log='other.log')]))
    ch2 = _ip(root, td, [rounds[0], r6b], _metrics())['chain']
    assert all('same_as' not in r for r in ch2['rows'])


def test_inprogress_idea_reason(monkeypatch):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    rounds = [rounds[0], dict(rounds[1], reason=None)]
    o = _ip(root, td, rounds, _metrics())['open_round']
    assert o['idea'] == 'Run the small Q8 kernel' and o['decision'] == 'd-r6'


def test_inprogress_open_round_no_commit(monkeypatch):
    _git(monkeypatch)
    recs = [_rec('V21', LO, dict(BASE), ts='2026-12-12T02:00:00')]
    root, td, rounds = _fx(recs)
    rounds = [dict(rounds[0]), dict(rounds[1])]
    rounds[1]['run'] = {'state': 'pending', 'commit': None, 'after': []}
    o = _ip(root, td, rounds, _metrics())['open_round']
    assert o['latest'] is None and o['verified'] is False and 'no round commit' in o['verified_reason']


def test_chain_head_cache(monkeypatch):
    calls = []
    head = ['h1' + '0' * 38]

    def fake(root, args, cache=True):
        calls.append((tuple(args), cache))
        if args[0] == 'rev-parse':
            return list(head)
        return [] if args[0] == 'rev-list' else []
    monkeypatch.setattr(perf_view, '_git_lines', fake)
    root, td, rounds = _fx(_records_main())
    _ip(root, td, rounds, _metrics())
    rp = [c for c in calls if c[0][0] == 'rev-parse']
    assert rp and all(c[1] is False for c in rp)
    rng = [a for a, _ in calls if a[0] in ('rev-list', 'log')]
    assert rng and all(not any(x.endswith('..HEAD') for x in a) for a in rng)
    assert any(f'{LO}..{head[0]}' in a for a in rng)
    # real helper: a new HEAD issues a new rev-list while the same HEAD is served from the cache
    import subprocess
    perf_view._git_lines_cache.clear()
    monkeypatch.undo()
    seen = []

    class R:
        returncode = 0
        stdout = ''

    def run(cmd, **kw):
        seen.append(tuple(cmd[3:]))
        r = R()
        r.stdout = head[0] + '\n' if cmd[3] == 'rev-parse' else ''
        return r
    monkeypatch.setattr(subprocess, 'run', run)
    for _ in range(2):
        perf_view._chain(root, td, rounds, _metrics(), {i: (100.0, True) for i in IDS})
    n1 = sum(1 for s in seen if s[0] == 'rev-list')
    head[0] = 'h2' + '0' * 38
    perf_view._chain(root, td, rounds, _metrics(), {i: (100.0, True) for i in IDS})
    assert n1 == 1 and sum(1 for s in seen if s[0] == 'rev-list') == 2
    perf_view._git_lines_cache.clear()


def test_steps_open_verify():
    def st(rounds, loop='open'):
        rows = perf_view._rows(rounds, _metrics())
        return {s['id']: s['state'] for s in perf_view._steps({'x': 1}, _metrics(), rows, loop)}['verify']
    closed = _rounds_open()[0]
    open_ = _rounds_open()[1]
    assert st([closed, open_]) == 'active'
    done = dict(open_, run=dict(open_['run'], after=[_pt('decode_4k', 72.0)]))
    assert st([closed, done]) == 'done'
    pend = dict(open_, run=dict(open_['run'], state='pending'))
    assert st([closed, pend]) == 'pending'
    assert st([closed, open_], loop='capped') == 'done'
    ip_rows = perf_view._rows([closed, open_], _metrics())
    steps = perf_view._steps({'x': 1}, _metrics(), ip_rows, 'open')
    pg = perf_view._progress([closed, open_], ip_rows, _metrics(), {'state': 'open'}, steps)
    assert pg['rounds'][-1]['cells']['verify'] == 'active'


def test_steps_pending_one_active(monkeypatch):
    _git(monkeypatch)
    closed, open_ = _rounds_open()
    pend = dict(open_, run=dict(open_['run'], state='pending', commit=None, after=None))
    done = dict(open_, run=dict(open_['run'], after=[_pt('decode_4k', 72.0)]))

    def view(r, loop='open'):
        rows = perf_view._rows([closed, r], _metrics())
        steps = perf_view._steps({'x': 1}, _metrics(), rows, loop)
        return {s['id']: s['state'] for s in steps}, rows, steps

    st, rows, steps = view(pend)
    assert (st['optimize'], st['verify']) == ('active', 'pending')
    st, _, _ = view(open_)                      # integrated, no recorded after
    assert (st['optimize'], st['verify']) == ('done', 'active')
    st, _, _ = view(done)
    assert (st['optimize'], st['verify']) == ('done', 'done')
    st, _, _ = view(pend, loop='capped')
    assert 'active' not in st.values()
    for r, first in ((pend, '4 '), (open_, '5 ')):
        st, rows, steps = view(r)
        assert sum(1 for v in st.values() if v == 'active') == 1
        pg = perf_view._progress([closed, r], rows, _metrics(), {'state': 'open'}, steps)
        assert pg['rounds'][-1]['cells'] == dict(profile=st['profile'], optimize=st['optimize'], verify=st['verify'],
                                                 exit=st['exit'])
        root, td, _ = _fx(_records_main())
        ip = perf_view._inprogress(td, root, [closed, r], rows, _metrics(), {'current': 'decode_4k'}, steps, None)
        assert ip['open_round']['step'].startswith(first), ip['open_round']['step']


def test_loop_may_block_closed_round():
    ms = [dict(id='decode_4k', pct=50.0, target_pct=75.0), dict(id='prefill_4k', pct=40.0, target_pct=60.0)]

    def mb(after):
        rd = [dict(metric='decode_4k', optimize='run', profiled=True, met=False,
                   run={'state': 'integrated', 'commit': 'c1', 'before': [_pt('decode_4k', 40.0)], 'after': after})]
        return perf_view._loop(rd, {}, ms, False, 'x', None, False)
    assert mb([_pt('decode_4k', 50.0)])['may_block'] is False
    assert mb(None)['may_block'] is True


def test_inprogress_chain_eligibility(monkeypatch):
    _git(monkeypatch)
    v = {'decode_4k': 90.0}
    bad = [_rec('V21', A1, v, outcome='FAIL'), _rec('V21', A1, v, machine='local'), _rec('V21', A1, v, at_base=True),
           _rec('V21', A1, v, base=101.0), _rec('V21', A1, v, remote_commit='zzz'), _rec('V21', 'feedface', v)]
    root, td, rounds = _fx(bad + [_rec('V21', A2, {'prefill_4k': 40.0})])
    ip = _ip(root, td, rounds, _metrics())
    ch = ip['chain']
    assert [r['index'] for r in ch['rows']] == [2] and list(ch['rows'][0]['points']) == ['prefill_4k']
    assert ch['remainder']['decode_4k'] == round(NOW['decode_4k'] - BASE['decode_4k'], 1)   # `now` is outside the chain
    assert 'outside the chain' in ch['remainder_reason']['decode_4k']
    _closure(ch)
    monkeypatch.setattr(perf_view, '_git_lines', lambda root, args, **kw: None)
    ip2 = _ip(root, td, rounds, _metrics())
    assert ip2['chain'] is None and ip2['chain_reason'] and ip2['open_round']['n'] == 2
    assert ip2['open_round']['verified_reason'].startswith('chain unavailable')
    print('PERFLEDGER inprogress-elig ok=1')


_HOT = """# Hotspots
### Ranked Hotspot Table
| Rank | Kernel / span | Time | % E2E share |
|---|---|---|---|
| 1 | `glue` | 3 s | 31% |
| 2 | `moe_fp4` | 2 s | 18% |
| skip | `at_floor` | 1 s | 5% |
| 3 | `router` | 1 s | 9% |
| 4 | `norm` | 1 s | 4% |
"""


def test_inprogress_ideas():
    root, td, rounds = _fx([])
    f = td / 'perf-hotspots-prefill_4k.md'
    f.write_text(_HOT, encoding='utf-8')
    r5, r6 = rounds
    at5 = perf_view._epoch(r5['at'])
    loop = {'current': 'prefill_4k'}

    def touch(p, t):
        os.utime(p, (t, t))
    touch(f, at5 + 3600)                                            # (a) newer than the closed r5 (no open round: cur = loop.current)
    ideas = perf_view._ideas(td, loop, [r5])
    assert [i['rank'] for i in ideas] == ['1', '2', '3'] and all(i['status'] == 'open' for i in ideas)
    assert ideas[0]['metric'] == 'prefill_4k' and ideas[0]['share'] == '31%' and ideas[0]['table'] == f.name
    touch(f, at5 - 3600)                                            # (b)
    assert perf_view._ideas(td, loop, [r5]) == []
    r5b = dict(r5, run=dict(r5['run'], result_at='2026-12-11T03:00:00Z'))   # (c) result_at wins over at
    touch(f, at5 + 3600)
    assert perf_view._ideas(td, loop, [r5b]) == []
    d = td / 'perf-hotspots-decode_4k.md'                           # (d) open round's own table, no closed decode_4k round
    d.write_text(_HOT, encoding='utf-8')
    at6 = perf_view._epoch(r6['at'])
    touch(d, at6 - 60)
    touch(f, at5 - 3600)                                            # (g) open round's point wins over loop.current
    g = perf_view._ideas(td, loop, [r5, r6])
    assert [i['rank'] for i in g] == ['1', '2', '3']
    assert all(i['metric'] == 'decode_4k' and i['table'] == 'perf-hotspots-decode_4k.md' for i in g)
    dl = {'current': 'decode_4k'}
    assert [i['rank'] for i in perf_view._ideas(td, dl, rounds)] == ['1', '2', '3']
    r4 = dict(r5, metric='decode_4k', at='2026-12-10T01:00:00Z',     # (e) a closed decode_4k round newer than the table
              run=dict(r5['run'], result_at='2026-12-12T00:30:00Z'))
    touch(d, perf_view._epoch('2026-12-12T00:00:00Z'))
    assert perf_view._ideas(td, dl, [r4, r5, r6]) == []
    assert perf_view._ideas(td, {'current': 'prefill_8k'}, [r5]) == []   # (f) no table
    print('PERFLEDGER inprogress-ideas ok=1')


_HOT2 = """# Hotspots
### Ranked Hotspot Table
| Rank | Kernel / span | Time | % E2E share |
|---|---|---|---|
| 1 | `old_a` | 3 s | 31% |
| 2 | `old_b` | 2 s | 18% |

## Round 8 re-profile
### Ranked Hotspot Table
| Rank | Kernel / span | Time | % E2E share |
|---|---|---|---|
| 1 | `new_a` | 3 s | 40% |
| 2 | `new_b` | 2 s | 18% |
| 3 | `new_c` | 1 s | 9% |
"""


def test_hotspots_last_section():
    root, td, rounds = _fx([])
    f = td / 'perf-hotspots-decode_4k.md'
    f.write_text(_HOT2, encoding='utf-8')
    assert 'old_a' in perf_view._hotspots(f.name, [td])[1][1]
    assert 'old_a' in perf_view._hotspots(f.name, [td], section='first')[1][1]
    last = perf_view._hotspots(f.name, [td], section='last')
    assert 'new_a' in last[1][1] and len(last) == 4
    at = perf_view._epoch(rounds[-1]['at'])
    os.utime(f, (at - 60, at - 60))
    ideas = perf_view._ideas(td, {'current': 'decode_4k'}, rounds)
    assert 'new_a' in ideas[0]['name']
    root2 = Path(laiath_tmp.mkdtemp(prefix='perfhot-'))
    child = perf_fixtures.build_loop(root2, 'open')
    hot = root2 / 'hot-two-tables.md'
    hot.write_text(_HOT2, encoding='utf-8')
    r = _rd('decode_4k', 'run', 'integrated', 'ea4b2b82b', 50.0, 58.0)
    r['table'] = str(hot)
    perf_fixtures._rewrite_rounds(child, [r])
    sec = perf_view.build(child.parent / 'ep', child)
    assert 'new_a' in sec['hotspots']['rows'][1][1]


_NODE = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8'),a=JSON.parse(process.argv[2]);
function fn(name){const i=html.indexOf('function '+name+'(');if(i<0)throw new Error('no '+name);
 let d=0,j=html.indexOf('{',i);for(;j<html.length;j++){if(html[j]==='{')d++;else if(html[j]==='}'&&--d===0)break;}
 return html.slice(i,j+1);}
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';this.title='';this.parentNode=null;}
 appendChild(c){c.parentNode=this;this.children.push(c);return c;} setAttribute(k,v){this.attrs[k]=String(v);}
 insertBefore(c,ref){c.parentNode=this;const i=ref?this.children.indexOf(ref):-1;if(i<0)this.children.push(c);else this.children.splice(i,0,c);return c;}
 addEventListener(){} get classList(){const s=this,L=()=>s.className.split(' ').filter(Boolean);
  return {add(c){if(!L().includes(c))s.className=(s.className+' '+c).trim();},remove(c){s.className=L().filter(x=>x!==c).join(' ');},
   contains(c){return L().includes(c);},toggle(c,f){const on=f===undefined?!L().includes(c):!!f;if(on)this.add(c);else this.remove(c);return on;}};}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 set textContent(v){this._t=String(v);this.children=[];} get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const names=['el','val','pfN','pfSg','pfWhyAcc','pfWhyAccInto','pfWhyBlock','pfKoMark','koIsn','koXs','koCut','koG','koSv','koIcons','koTreeSvg','koSweepBlock','koDash','pfOptimizations','pfWfFull','pfWorkflow','pfHM','pfNow','pfChain','pfProgress','pfKernels'];
const ctx={document:{createElement:t=>new N(t),createElementNS:(ns,t)=>new N(t),createTextNode:t=>{const n=new N('#');n._t=t;return n;}},String,Number,Math,Object,Array,Date,skewMs:0};
const koIc=html.match(/var KO_ICONS=\{[^\n]*\};/);if(!koIc)throw new Error('no KO_ICONS');
vm.runInNewContext('var KO_STEP={};\n'+koIc[0]+'\n'+names.map(fn).join('\n')+'\n'+names.map(n=>'this.'+n+'='+n+';').join(''),ctx);
let box;
box=ctx[a.fn](a.pf,a.s||{});
const out=[];
function walk(n,anc){const id=n.attrs.id||null;out.push({tag:n.tag,id:id,cls:n.className,text:n.textContent,anc:anc.slice(),attrs:n.attrs,title:n.title});
 n.children.forEach(c=>walk(c,id?anc.concat([id]):anc));}
walk(box,[]);
console.log(JSON.stringify(out));
"""

_PAGE = HERE.parent / 'scripts' / 'static' / 'index.html'


def _render(fn, pf, s=None):
    import shutil
    import subprocess
    node = shutil.which('node')
    assert node, 'node not on PATH'
    r = subprocess.run([node, '-e', _NODE, str(_PAGE), json.dumps(dict(fn=fn, pf=pf, s=s or {}))], capture_output=True,
                       text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _lrow(n, verdict, ap):
    return {'n': n, 'metric': 'decode_4k', 'category': 'kernel tune', 'verdict': verdict, 'before_pct': 50.0, 'after_pct': ap,
            'how': 'x', 'side': [], 'reason': None}


def _ip_page(ip, **kw):
    return _render('pfProgress', dict({'inprogress': ip, 'metrics': _metrics(), 'steps': [], 'progress': None}, **kw))


def test_page_inprogress(monkeypatch):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    ip = _ip(root, td, rounds, _metrics())
    nodes = _ip_page(ip)
    by = {n['id']: n for n in nodes if n['id']}
    chain = by['perf-chain']['text']
    assert f'{A1[:9]} perf(inkling2)' in chain and 'unexplained' not in chain
    firsts = [n for n in nodes if n['tag'] == 'td' and 'perf-chain' in n['anc'] and n['text'] in ('now', 'unexplained')]
    assert len(firsts) == 1
    assert 'working tree (sync sync0369c)' in chain
    ip['chain']['baseline']['decode_8k']['label'] = 'R1 after'
    mixed = ' '.join(n['text'] for n in _ip_page(ip) if n['tag'] == 'td')
    assert 'baseline (mixed)' in mixed
    led =[_lrow(1, 'accepted', 58.0), _lrow(2, 'accepted', 60.0), _lrow(3, 'open', None)]
    on = _render('pfOptimizations', {'ledger': led, 'metrics': [{'id': 'decode_4k', 'pct': 61.0}]})
    assert sum(1 for n in on if 'po-row' in n['cls'].split()) == 2
    txt = ' '.join(n['text'] for n in on if n['cls'] in ('po-sum', 'po-pts'))
    assert 'last closed round' in txt and '1 in progress' in txt and '60.0%' in txt and '61.0' not in txt
    print('PERFLEDGER page-inprogress ok=1')


def test_inprogress_inflight(monkeypatch):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    (td / 'debug-graph-1.json').write_text(json.dumps({'experiments': [
        {'id': 'e1', 'status': 'running', 'title': 'T one'}, {'id': 'e2', 'status': 'done'}]}), encoding='utf-8')
    (td / 'debug-graph-2.json').write_text(json.dumps({'experiments': [
        {'id': 'e3', 'status': 'pending'}, {'id': 'e4', 'status': 'failed'}]}), encoding='utf-8')
    (td / 'debug-graph-3.json').write_text('{not json', encoding='utf-8')
    wf = {'present': True, 'current': 'test', 'run_id': 'r-1', 'run_dir': '.runs/r-1', 'stages': {'test': 'active'}}
    ip = _ip(root, td, rounds, _metrics(), workflow=wf)
    fl = ip['in_flight']
    assert [f['kind'] for f in fl] == ['round', 'workflow', 'experiment', 'experiment']
    assert fl[1]['label'] == 'tuning run r-1 stage test' and fl[1]['status'] == 'active' and fl[1]['source'] == '.runs/r-1'
    assert [(f['label'], f['status'], f['source']) for f in fl[2:]] == [
        ('T one', 'running', 'debug-graph-1.json#e1'), ('e3', 'pending', 'debug-graph-2.json#e3')]
    assert A3 not in json.dumps(fl) + json.dumps(ip['ideas']) and json.dumps(ip['chain']['untested']).count(A3) == 1
    assert [f['kind'] for f in _ip(root, td, rounds, _metrics(), workflow=dict(wf, current=None))['in_flight']] == [
        'round', 'experiment', 'experiment']
    assert [f['kind'] for f in _ip(root, td, rounds, _metrics(), workflow={'present': False})['in_flight']] == [
        'round', 'experiment', 'experiment']
    nodes = _ip_page(ip)
    ip['in_flight'].append(dict(kind='experiment', label='gone1', status='failed', source='x#1'))
    ip['in_flight'].append(dict(kind='experiment', label='gone2', status='cancelled', source='x#2'))
    nodes = _ip_page(ip)
    fl = [n for n in nodes if n['id'] == 'perf-inflight']
    assert 'gone1' not in fl[0]['text'] and 'gone2' not in fl[0]['text']
    ip_none = dict(ip, in_flight=[f for f in ip['in_flight'] if f['kind'] != 'experiment'])
    assert not [n for n in _ip_page(ip_none) if n['id'] == 'perf-inflight']
    assert len(fl) == 1 and 'T one' in fl[0]['text'] and 'e3' in fl[0]['text'] and 'tuning run' not in fl[0]['text']
    alltext = ' '.join(n['text'] for n in nodes)
    assert 'Being verified' not in alltext and 'In progress' not in alltext
    print('PERFLEDGER inprogress-inflight ok=1')


_LOOP = {'state': 'open', 'current': 'prefill_4k', 'phases': {'prefill': {'k': 2, 'cap': 5}, 'decode': {'k': 4, 'cap': 5}},
         'plateau': {'count': 1, 'of': 3, 'judged': 4}}


def _prog_rounds(last_closed=False):
    def run(after):
        return {'state': 'integrated', 'commit': 'cabc', 'before': [_pt('decode_4k', 50.0)], 'after': after}
    return [dict(metric='decode_4k', optimize='run', profiled=True, met=False, run=run([_pt('decode_4k', 68.5)])),
            dict(metric='prefill_4k', optimize='declined', profiled=True, met=False),
            dict(metric='decode_8k', optimize='run', profiled=True, met=False,
                 run=run([{'id': 'decode_8k', 'pct': None, 'measured': None, 'unmeasured': 'no run'}])),
            dict(metric='prefill_8k', optimize='run', profiled=True, met=False, run=run(None)),
            dict(metric='decode_4k', optimize='run', profiled=True, met=False,
                 run=run([_pt('decode_4k', 70.0)] if last_closed else None))]


def _prog(last_closed=False):
    mets = [dict(id='decode_4k', pct=70.9, target_pct=75.0, gap_to_target_pct=4.1, first_pct=51.5),
            dict(id='prefill_4k', pct=49.1, target_pct=60.0, gap_to_target_pct=10.9, first_pct=5.4)]
    rd = _prog_rounds(last_closed)
    rows = perf_view._rows(rd, mets)
    steps = perf_view._steps({'x': 1}, mets, rows, 'open')
    return perf_view._progress(rd, rows, mets, _LOOP, steps), steps


def test_progress_grid():
    pg, steps = _prog()
    cells = [r['cells'] for r in pg['rounds']]
    assert [r['n'] for r in pg['rounds']] == [1, 2, 3, 4, 5]
    assert cells[0] == dict(profile='done', optimize='done', verify='done', exit='no')
    assert cells[1]['optimize'] == 'skipped' and cells[1]['verify'] == 'skipped'
    assert cells[2]['verify'] == 'unmeasured' and cells[3]['verify'] == 'active'
    st = {s['id']: s['state'] for s in steps}
    assert cells[4] == dict(profile=st['profile'], optimize=st['optimize'], verify=st['verify'], exit=st['exit'])
    assert pg['next'] is None
    assert pg['caps'] == dict(phases=_LOOP['phases'], plateau=_LOOP['plateau'], min_gain_pp=0.5)
    p = {x['id']: x for x in pg['points']}
    assert p['decode_4k'] == dict(id='decode_4k', pct=70.9, target_pct=75.0, gap_pp=4.1, first_pct=51.5, last_closed_pct=68.5)
    assert p['prefill_4k']['last_closed_pct'] is None
    pg2, _ = _prog(last_closed=True)
    assert pg2['next'] == {'metric': 'prefill_4k', 'phase': 'prefill'} and pg2['points'][0]['last_closed_pct'] == 70.0
    print('PERFLEDGER progress-grid ok=1')


def test_page_progress():
    pg, steps = _prog()
    wf = {'present': True, 'current': 'test', 'run_id': 'r-1', 'tries': 3, 'budget_used': 4, 'budget_max': 10, 'kept': 1,
          'dropped': 2}
    idle = {'open_round': None, 'idle': 'No round open · next point prefill_4k (prefill) · step 1 Profile', 'in_flight': [],
            'ideas': [], 'chain': None, 'chain_reason': 'x'}
    nodes = _render('pfProgress', {'progress': pg, 'steps': steps, 'workflow': wf, 'metrics': [], 'inprogress': idle})
    ids = [n['id'] for n in nodes if n['id']]
    assert ids.count('perf-workflow') == 1 and ids.count('perf-steps') == 1
    for k in ('perf-progress', 'perf-now', 'perf-progress-grid', 'perf-caps', 'perf-targets-bar', 'perf-chain'):
        assert ids.count(k) == 1, k
    wfn = next(n for n in nodes if n['id'] == 'perf-workflow')
    assert 'perf-progress' in wfn['anc'] and 'perf-now' in wfn['anc'] and 'KO run r-1' in wfn['text']
    stn = next(n for n in nodes if n['id'] == 'perf-steps')
    assert 'perf-now' in stn['anc'] and 'perf-progress-grid' not in stn['anc']        # the stepper replaced the chip strip
    assert not [n for n in nodes if n['cls'].startswith('pf-step ')]
    dots = [n for n in nodes if n['cls'].startswith('pn-st ')]
    assert len(dots) == len(steps)
    assert sum(1 for n in nodes if 'pf-pround' in n['cls'].split()) == 5
    assert not any('pf-pshared' in n['cls'].split() for n in nodes)
    notes = [n for n in nodes if 'pf-note' in n['cls'].split() and n['text'].startswith('shared:') and 'perf-progress-grid' in n['anc']]
    assert len(notes) == 1
    caps = next(n for n in nodes if n['id'] == 'perf-caps')['text']
    assert '2/5' in caps and '4/5' in caps and '1/3' in caps
    assert '#' not in caps and '..' not in caps
    cells = [n for n in nodes if 'pf-capcell' in n['cls'].split() and 'perf-caps' in n['anc']]
    assert len(cells) == 5 + 5 + 3 and sum(1 for n in cells if 'on' in n['cls'].split()) == 2 + 4 + 1
    assert sum(1 for n in nodes if n['cls'] == 'pf-tbar') == len(pg['points']) == 2
    assert len(re.findall(r'pfWorkflow\(', _PAGE.read_text(encoding='utf-8'))) == 2     # definition + the pfNow call
    print('PERFLEDGER page-progress ok=1')


def _run_views(pf):
    """Run ids with a full view on the page (Now Panel `#perf-workflow` holding `#perf-ko-kernel`, or a
    `details.ko-run` block holding a kernel panel and a kernel roofline card)."""
    got = []
    for n in _render('pfProgress', pf) + _render('pfKernels', pf):
        full = n['id'] == 'perf-workflow' and 'Kernel panel:' in n['text']
        if full or n['tag'] == 'details' and n['cls'] == 'ko-run':
            if 'Kernel panel:' in n['text'] and 'Kernel roofline' in n['text']:
                got += [r for r in ('r-1', 'r-0') if r in n['text']]
    return sorted(got)


def test_page_workflow_run_shown_without_open_round():
    """The workflow run with no open tuning round (Now Panel shows one line) still gets its per-run block; with an open
    tuning round its full view is in the Now Panel and pfKernels leaves it out. A run rendered nowhere fails."""
    pg, steps = _prog()
    kv = {'present': False, 'reason': 'kv absent'}
    runs = [dict(run_id=rid, kernel='k-' + rid, attempts=[], kernel_roofline={}, kernel_view=kv) for rid in ('r-1', 'r-0')]
    wf = {'present': True, 'current': 'summary', 'run_id': 'r-1', 'tries': 2, 'budget_used': 2, 'budget_max': 10,
          'kept': 1, 'dropped': 1, 'kernel_view': kv}
    idle = {'open_round': None, 'idle': 'Loop undetermined', 'in_flight': [], 'ideas': [], 'chain': None, 'chain_reason': 'x'}
    pf = {'progress': pg, 'steps': steps, 'workflow': wf, 'metrics': [], 'inprogress': idle,
          'kernels': {'present': True, 'runs': runs}}
    assert _run_views(pf) == ['r-0', 'r-1']
    blocks = [n for n in _render('pfKernels', pf) if n['tag'] == 'details' and n['cls'] == 'ko-run']
    assert 'r-1' in blocks[0]['text'] and len(blocks) == 2
    tu = {'best_speedup': 1.2, 'run_id': 'r-1', 'kernel': 'k-r-1', 'attempts': [], 'kernel_view': kv}
    op = dict(idle, open_round={'n': 2, 'metric': 'decode_4k', 'tuning': tu})
    assert _run_views(dict(pf, inprogress=op)) == ['r-0', 'r-1']
    assert ['r-0' in n['text'] for n in _render('pfKernels', dict(pf, inprogress=op))
            if n['tag'] == 'details' and n['cls'] == 'ko-run'] == [True]
    print('PERFLEDGER workflow-run-shown ok=1')


# ---- I15 (WP-PERF-NOW): the Now panel, plan.md section 26.6 ----
def _ip_reason(monkeypatch, reason, run=None):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    rounds = [rounds[0], dict(rounds[1], reason=reason)]
    if run is not None:
        rounds[1]['run'] = run
    return root, td, rounds


def _with_steps(td, root, rounds, active, metrics=None):
    metrics = metrics or _metrics()
    rows = perf_view._rows(rounds, metrics)
    steps = [dict(s, state='active' if s['id'] == active else 'pending')
             for s in perf_view._steps({'x': 1}, metrics, rows, 'open')]
    return perf_view._inprogress(td, root, rounds, rows, metrics, {'current': 'prefill_4k'}, steps, None)['open_round']


def test_now_open_round_idea_steps_and_counts(monkeypatch):
    root, td, rounds = _ip_reason(monkeypatch, 'round 2 decode_4k: tune x (d-a) (d-b)')
    o = _ip(root, td, rounds, _metrics())['open_round']
    assert o['idea'] == 'tune x' and o['idea_refs'] == ['d-a', 'd-b', 'd-r6']
    assert o['idea_raw'] == 'round 2 decode_4k: tune x (d-a) (d-b)'
    root, td, rounds = _ip_reason(monkeypatch, 'round 3 decode_4k: tune x')     # another round's prefix stays
    assert _ip(root, td, rounds, _metrics())['open_round']['idea'] == 'round 3 decode_4k: tune x'
    ms = [dict(x, target_pct=75.0, gap_to_target_pct=round(75.0 - x['pct'], 1)) for x in _metrics()]
    root, td, rounds = _ip_reason(monkeypatch, 'x')
    o = _with_steps(td, root, rounds, 'verify', ms)                              # integrated with a commit, 2+ points missing
    assert len(o['counts_when']) == 1 and 'decode_8k' in o['counts_when'][0] and LO[:9] in o['counts_when'][0]
    assert (o['before_pct'], o['target_pct'], o['gap_pp']) == (NOW['decode_4k'], 75.0, round(75.0 - NOW['decode_4k'], 1))
    root, td, rounds = _ip_reason(monkeypatch, 'x', {'state': 'pending', 'commit': None, 'after': []})
    o = _with_steps(td, root, rounds, 'optimize')
    assert o['step_n'] == 4 and o['step_label'] == 'Tune kernels' and len(o['counts_when']) == 4
    assert o['counts_when'][0].startswith('tuning run returns')
    assert o['before_pct'] == NOW['decode_4k'] and o['target_pct'] is None
    o = _with_steps(td, root, rounds, 'verify')                                  # verify without a commit: the last two gates
    assert o['counts_when'] == ['round result recorded with its commit', 'perf cases PASS at that commit (step 5)']


def test_now_idle(monkeypatch):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    closed = [rounds[0], dict(rounds[1], run=dict(rounds[1]['run'], after=[_pt(k, v) for k, v in NOW.items()]))]
    rows = perf_view._rows(closed, _metrics())
    steps = perf_view._steps({'x': 1}, _metrics(), rows, 'open')
    lp = {'state': 'open', 'current': 'prefill_4k', 'reason': 'r'}
    ip = perf_view._inprogress(td, root, closed, rows, _metrics(), lp, steps, None)
    assert ip['open_round'] is None and ip['idle'].startswith('No round open · next point prefill_4k (prefill)')
    ip = perf_view._inprogress(td, root, closed, rows, _metrics(), dict(lp, state='exited', reason='goal met'), steps, None)
    assert ip['idle'] == 'Loop exited: goal met'


_HOT3 = """# H
### Ranked Hotspot Table
| Rank | Kernel / span | % of token | Recoverable |
|---|---|---|---|
| 1 | `k_a` plain | 30% | up to 2.0 ms (note) |
| 2 | `k_tuned` x | 20% | about 1.0 ms; more |
| 3 | `k_c` | 10% | a very long recoverable cell that exceeds the limit |
| 4 | k_d (detail) | 5% | - |
"""


def test_ideas_short_tuned(monkeypatch):
    root, td, rounds = _fx([])
    f = td / 'perf-hotspots-decode_4k.md'
    f.write_text(_HOT3, encoding='utf-8')
    at6 = perf_view._epoch(rounds[1]['at'])
    os.utime(f, (at6 - 60, at6 - 60))
    loop = {'current': 'decode_4k'}
    base = perf_view._ideas(td, loop, rounds)
    assert [i['rank'] for i in base] == ['1', '2', '3']
    assert base[0]['share'] == '30%' and base[0]['short'] == 'k_a' and base[0]['full'] == '`k_a` plain'
    assert base[0]['recoverable'] == 'up to 2.0 ms' and base[1]['recoverable'] == 'about 1.0 ms'
    assert len(base[2]['recoverable']) <= 24
    wf = {'kernel': 'k_tuned_decode', 'combination': ['k_tuned'], 'for_round': True}
    cut = perf_view._ideas(td, loop, rounds, wf)
    assert [i['rank'] for i in cut] == ['1', '3', '4'] and cut[2]['short'] == 'k_d'
    assert [i['rank'] for i in perf_view._ideas(td, loop, rounds, dict(wf, for_round=False))] == ['1', '2', '3']


def test_chain_summary(monkeypatch):
    _git(monkeypatch)
    root, td, rounds = _fx([_rec('V21', LO, dict(BASE), ts='2026-12-12T02:00:00')])
    ch = _ip(root, td, rounds, _metrics(BASE))['chain']
    assert ch['all_zero'] is True and ch['summary'][0] == 'now = R2 before'
    assert ch['summary'][-1].startswith('1 later laiath/ commit(s) not measured yet') or A1[:9] in ch['summary'][-1]
    assert not any('unexplained' in x for x in ch['summary'])
    _closure(ch)
    root, td, rounds = _fx(_records_main())
    ch = _ip(root, td, rounds, _metrics())['chain']
    assert ch['all_zero'] is False and any('+3.8 pp' in x for x in ch['summary'])
    assert any(x.startswith('1 later laiath/ commit(s) not measured yet (' + A3[:9] + ')') for x in ch['summary'])
    _closure(ch)
    nz = _ip(root, td, rounds, _metrics(dict(NOW, decode_8k=74.6)))['chain']
    assert any(x == 'decode_8k +1.5 pp unexplained' for x in nz['summary'])


def _now_pf(ip, **kw):
    return dict({'inprogress': ip, 'metrics': _metrics(), 'steps': [{'label': str(i), 'state': 'pending'} for i in range(6)],
                 'progress': None}, **kw)


def _open_ip(monkeypatch, tuning=None, ideas=None, zero=False):
    _git(monkeypatch)
    root, td, rounds = _fx([_rec('V21', LO, dict(BASE))] if zero else _records_main())
    ip = _ip(root, td, rounds, _metrics(BASE if zero else None))
    ip['open_round'].update(tuning=tuning, step_n=4, step_label='Tune kernels')
    ip['ideas'] = ideas or []
    return ip


def test_page_now_panel(monkeypatch):
    tu = dict(run_id='run-x', kernel='kern_a', host='h1', launched_at='2026-12-12T05:32:10Z', for_round=True,
              state='results not copied back yet')
    ideas = [dict(metric='decode_4k', rank='3', name='n', short='k_c', full='`k_c` full text', recoverable='up to 3.1 ms',
                  share='5.4%', table='t.md', table_at='2026-12-12T05:25:00Z', status='open')]
    ip = _open_ip(monkeypatch, tu, ideas)
    ip['open_round'].update(idea='tune x', idea_refs=['d-a', 'd-r6'], counts_when=['a', 'b'], before_pct=70.9, target_pct=75.0,
                            gap_pp=4.1)
    nodes = _render('pfProgress', _now_pf(ip))
    ids = [n['id'] for n in nodes if n['id']]
    under = [i for i in ids if i in ('perf-now', 'perf-progress-grid', 'perf-targets-bar', 'perf-chain')]
    assert ids[0] == 'perf-progress' and under == ['perf-progress-grid', 'perf-targets-bar', 'perf-chain', 'perf-now']
    assert ids.index('perf-progress') < ids.index('perf-chain') < ids.index('perf-now')   # overall block before the Now panel
    h3s = [(n['text'], n['anc']) for n in nodes if n['tag'] == 'h3']
    assert h3s[0][0] == 'Overall Status' and 'perf-overall' in h3s[0][1] and 'perf-progress' in h3s[0][1]
    assert any(t == 'Now Panel' and 'perf-now' in a for t, a in h3s) and not any(t == 'Perf workflow progress' for t, _ in h3s)
    assert ids.index('perf-overall') < ids.index('perf-now')
    assert not any('perf-overall' in n['anc'] for n in nodes if n['id'] == 'perf-now')   # side by side, not nested
    assert not any('perf-now' in n['anc'] for n in nodes if n['id'] == 'perf-overall')
    head = next(n for n in nodes if 'pn-head' in n['cls'].split())
    assert head['text'].startswith('R2decode 4koptimizing kern_a'), head['text']   # chip, metric, kernel chip (no gaps: separate spans)
    assert any(n['cls'] == 'ko-kn' and n['text'] == 'optimizing kern_a' for n in nodes)
    assert 'step 4 of 6' not in ' '.join(n['text'] for n in nodes)
    assert len([n for n in nodes if n['cls'].startswith('pn-st ')]) == 6
    idea = next(n for n in nodes if 'pn-idea' in n['cls'].split())
    assert idea['text'] == 'tune x' and idea['title'] == 'd-a, d-r6'
    ans = _now_pf(ip, steps=[{'id': 'optimize', 'label': 'Tune kernels', 'state': 'active'}])    # offer answered: idea line hidden
    assert not [n for n in _render('pfProgress', ans) if 'pn-idea' in n['cls'].split()]
    for bad in ('latest:', 'verified:', 'Being verified', '(d-'):
        assert bad not in ' '.join(n['text'] for n in nodes), bad
    text = ' '.join(n['text'] for n in nodes if 'pn-blk' in n['cls'].split())
    assert not [n for n in nodes if 'pn-row' in n['cls'].split() or n['cls'] == 'pn-l']      # no flush-left label column
    assert any(n['cls'] == 'pn-sec' and n['text'] == 'Gap to target' for n in nodes)
    wfn = next(n for n in nodes if n['id'] == 'perf-workflow')
    assert 'perf-now' in wfn['anc'] and wfn['text'] == 'kern_a · run run-x on h1 · launched 05:32Z · results not copied back yet'
    assert '70.9 % of roofline → target 75 % · gap 4.1 pp' in text
    cd = next(n for n in nodes if n['tag'] == 'details' and 'pn-det' in n['cls'].split())
    assert 'open' not in cd['attrs'] and cd['text'].startswith('What counts as round done') and '1 a' in cd['text'] and '2 b' in cd['text']
    assert 'Other candidates' not in ' '.join(n['text'] for n in nodes) and 'k_c' not in ' '.join(n['text'] for n in nodes)
    assert not any(n['id'] == 'perf-inflight' for n in nodes)
    ch = next(n for n in nodes if n['id'] == 'perf-chain')
    assert ch['tag'] == 'details' and 'open' in ch['attrs'] and 'Where "now" comes from: now = ' in ch['text']
    ip2 = _open_ip(monkeypatch)                      # nothing to show: no row for tuning, result, counts, candidates
    ip2['open_round'].update(idea=None, idea_refs=[], counts_when=[], before_pct=None, target_pct=None, gap_pp=None)
    rows2 = [n for n in _render('pfProgress', _now_pf(ip2)) if 'pn-blk' in n['cls'].split()]
    assert len(rows2) == 1 and 'pn-gaprow' in rows2[0]['cls'].split()             # only the gap row, shown as '-' with its reason
    assert rows2[0]['text'].startswith('Gap to target- of roofline → target - · gap -') and 'no measurement' in rows2[0]['text']
    idle = dict(ip2, open_round=None, idle='Loop exited: goal met')                # no open round: the head is the idle line
    nodes = _render('pfProgress', _now_pf(idle))
    assert next(n for n in nodes if 'pn-head' in n['cls'].split())['text'] == 'Loop exited: goal met'
    assert 'pfInProgress' not in _PAGE.read_text(encoding='utf-8')


def test_page_now_chain_zero_cells(monkeypatch):
    ip = _open_ip(monkeypatch, zero=True)
    ch = ip['chain']
    assert ch['all_zero'] is True
    nodes = _render('pfProgress', _now_pf(ip))
    c = next(n for n in nodes if n['id'] == 'perf-chain')
    assert c['tag'] == 'details' and 'open' not in c['attrs']
    tds = [n for n in nodes if n['tag'] == 'td' and 'perf-chain' in n['anc']]
    assert not any(n['text'] == 'unexplained' for n in tds)
    zero = [n for n in tds if n['text'] == '·']
    assert zero and all(n['title'] == 'no change' for n in zero)
    ch['remainder']['decode_4k'] = 1.5
    ch['all_zero'] = False
    nodes = _render('pfProgress', _now_pf(ip))
    assert any(n['tag'] == 'td' and n['text'] == 'unexplained' for n in nodes)
    assert 'open' in next(n for n in nodes if n['id'] == 'perf-chain')['attrs']


def _ko_page_data(finished=False, absent=False):
    # verdict / best_then as perf_view._ko_tree writes them for a first kept attempt with a speedup (new best)
    # budget_written*: the run-written budget perf_view now adds per attempt (the Budget card shows it)
    att = {'node': 1, 'change': 'chg', 'speedup': 1.149, 'kept': True, 'budget_used': 1,
           'budget_written': 1, 'budget_written_src': '24_design_agent_input.json', 'budget_written_reason': None,
           'verdict': 'new_best', 'verdict_text': 'new best', 'best_then': 0,
           'support': {'ok': True, 'cases': [{'name': 'gate_up', 'ok': True, 'latency_ms': 0.203, 'baseline_ms': 0.197,
                                              'status': 'slower_warn'}], 'missing': ['down']}}
    tu = dict(run_id='r8', kernel='kern', host='h1', launched_at='2026-12-12T05:32:00Z', for_round=True,
              state='results not copied back yet')
    stages = {k: 'done' for k in perf_view._WF_STAGES}
    notes = {}
    if not absent:
        if not finished:
            stages.update(engine='active', summary='pending')
            notes['engine'] = 'integration since 06:15Z'
        tu.update(best_speedup=1.149, target_speedup=1.2, target_met=False, mode='m', budget_used=1, budget_max=10,
                  baseline_ms=0.141, finished=finished, finished_at='2026-12-12T07:02:00Z' if finished else None,
                  integration='integrated' if finished else None, report=finished, mirror_at=None, attempts_more=0,
                  loop_back=None if finished else 'partial credit: 1.149x < target 1.2x', attempts=[att], agent=None)
    wf = dict(present=not absent, stages=stages, notes=notes, current='engine')
    return tu, wf, att


def _ko_cards(nodes):
    # the cards of the dashboard (div.ko-card; svg and the contract cards use other classes)
    return [n for n in nodes if 'ko-card' in n['cls'].split() and 'perf-workflow' in n['anc']]


def _ko_absent(nodes):
    # cards collapsed into the dim absent strip: span.ko-na carrying data-card (the card title)
    return [n['attrs']['data-card'] for n in nodes if n['attrs'].get('data-card') and 'perf-workflow' in n['anc']]


def _ko_sn(nodes):
    # tree rows of the dashboard: svg g.ko-sn, the class list is an attribute (svg has no className)
    return [n['attrs']['class'].split() for n in nodes if n['tag'] == 'g' and 'ko-sn' in n['attrs'].get('class', '').split()]


def _ko_page(monkeypatch, finished=False, absent=False):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    ip = _ip(root, td, rounds, _metrics())
    tu, wf, att = _ko_page_data(finished, absent)
    ip['open_round']['tuning'] = tu
    nodes = _render('pfProgress', {'inprogress': ip, 'metrics': _metrics(), 'steps': [], 'progress': None, 'workflow': wf})
    return nodes, att


def test_page_ko_running(monkeypatch):
    nodes, _ = _ko_page(monkeypatch)
    wfn = [n for n in nodes if n['id'] == 'perf-workflow']
    assert len(wfn) == 1
    strips = [n for n in nodes if n['cls'] == 'ko-strip']
    chips = [n for n in nodes if n['cls'].startswith('ko-chip')]
    act = [n for n in chips if 'active' in n['cls'].split()]
    assert len(strips) == 1 and len(chips) == 8 and len(act) == 1 and 'since' in act[0]['text']
    cards = _ko_cards(nodes)
    heads = ['Time per call', 'Speedup vs node 0', 'Kernel roofline', 'Budget', 'HW', 'Stall reasons', 'Asm', 'Measurement:']
    slots = [c['text'] for c in cards] + _ko_absent(nodes)      # a card with no value collapses into the absent strip
    assert len(slots) == 8 and all(any(t.startswith(h) for t in slots) for h in heads), slots
    score = ' '.join(c['text'] for c in cards)
    assert all(x in score for x in ('1 / 10', '1.15x')), score      # attempt budget used / max, best speedup of step 1
    scrub = [n for n in nodes if n['tag'] == 'input' and n['cls'] == 'ko-scrub' and 'perf-workflow' in n['anc']]
    assert len(scrub) == 1                                                            # one attempt scrubber per run
    assert len([n for n in nodes if n['cls'] == 'ko-bud']) == 1                       # budget bar (one <i> inside)
    sn = _ko_sn(nodes)
    assert len(sn) == 1 and 'kept' in sn[0], sn                                       # one tree row for the one attempt, kept
    more = [n for n in nodes if n['tag'] == 'details' and n['cls'] == 'ko-more']
    assert len(more) == 1 and 'open' not in more[0]['attrs'] and more[0]['text'].startswith('more: stages, attempts')
    row = next(n for n in nodes if n['cls'] == 'ko-att')
    assert row['text'].startswith('#1chg') and 'kept' in row['text']
    assert any(n['cls'] == 'ko-g bad' for n in nodes)                                 # guard 1/2 ok with a slower_warn case
    att = next(n for n in nodes if n['cls'] == 'ko-att')['text']
    assert 'guard 1/2 ok' in att and '1 not run' in att and 'gate_up slower_warn' in att, att
    assert any(n['cls'] == 'ko-why' and 'partial credit' in n['text'] for n in nodes)


def test_page_ko_finished_and_absent(monkeypatch):
    nodes, _ = _ko_page(monkeypatch, finished=True)
    head = next(n for n in nodes if n['cls'] == 'ko-head')['text']
    score = ' '.join(c['text'] for c in _ko_cards(nodes))
    assert 'finished' in head and '1.15x' in score, (head, score)      # head says finished; the speedup card keeps the best value
    nodes, _ = _ko_page(monkeypatch, absent=True)
    assert not [n for n in nodes if n['cls'] == 'ko-strip']
    assert 'results not copied back yet' in next(n for n in nodes if n['id'] == 'perf-workflow')['text']


def test_page_ko_kernels_guard():
    _, _, att = _ko_page_data()
    run = dict(run_id='r8', kernel='kern', round=None, round_reason='r', share_pct=None, share_reason='s', base_ms=0.141,
               best_ms=0.12, speedup=1.15, speed_reason=None, kernel_reason=None, target_speedup=1.2, best_speedup=1.149,
               attempts=[dict(att, direction='micro', skills=[], skills_reason='none', reason=None)])
    nodes = _render('pfKernels', {'kernels': {'present': True, 'reason': None, 'runs': [run]}})
    cells = [n['text'] for n in nodes if n['tag'] in ('td', 'th')]
    assert 'guard' in cells and '1/2' in cells and 'target 1.20x · best 1.15x' in cells, cells


def _ko_loop_page(monkeypatch, tries=3, kept=1, dropped=1, stage='write', budget_max=8, finished=False, met=False):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    ip = _ip(root, td, rounds, _metrics())
    tu, wf, att = _ko_page_data(finished)
    tu.update(budget_max=budget_max, target_met=met, finished=finished)
    wf.update(tries=tries, kept=kept, dropped=dropped)
    wf['stages'] = {k: 'pending' for k in perf_view._WF_STAGES}
    wf['stages'].update(accept='done', reference='done')
    if finished:
        wf['stages'] = {k: 'done' for k in perf_view._WF_STAGES}
    else:
        wf['stages'][stage] = 'active'
    wf['notes'] = {}
    ip['open_round']['tuning'] = tu
    return _render('pfProgress', {'inprogress': ip, 'metrics': _metrics(), 'steps': [], 'progress': None, 'workflow': wf})


def test_page_ko_loop_box_labels_and_progress(monkeypatch):
    nodes = _ko_loop_page(monkeypatch)
    chips = [n['text'] for n in nodes if n['cls'].startswith('ko-chip')]
    assert chips == ['Acceptjob', 'Referencerun', 'Proposechange', 'Writekernelattempt #1', 'Test andtime', 'Keep ordrop',
                     'Add toengine', 'Summary'], chips
    loop = next(n for n in nodes if n['cls'] == 'ko-loop')
    assert 'repeat per attempt · now attempt 3 / 8' in loop['text'] and '↺ next attempt' in loop['text']
    bud = next(c for c in _ko_cards(nodes) if c['text'].startswith('Budget'))
    assert bud['text'].startswith('Budget1 / 8') and 'complete' not in bud['text'], bud['text']   # attempts of the data / budget_max
    assert any(n['tag'] == 'div' and n['cls'] == 'ko-bud' for n in nodes)
    run_seg = [n for n in nodes if n['cls'].startswith('ko-seg')]
    assert run_seg


def test_page_ko_progress_early_end_and_missing(monkeypatch):
    nodes = _ko_loop_page(monkeypatch, tries=3, kept=2, dropped=1, finished=True, met=True)
    bud = next(c for c in _ko_cards(nodes) if c['text'].startswith('Budget'))
    assert bud['text'].startswith('Budget1 / 8'), bud['text']
    loop = next(n for n in nodes if n['cls'] == 'ko-loop')
    assert '3 attempts used / 8' in loop['text'], loop['text']
    nodes = _ko_loop_page(monkeypatch, budget_max=None)
    bud = next(c for c in _ko_cards(nodes) if c['text'].startswith('Budget'))
    assert bud['text'].startswith('Budget1 / —'), bud['text']                      # no cap: a dim dash, never an inferred value
    na = [n for n in nodes if n['cls'] == 'ko-na' and 'budget_max' in n['title']]
    assert na and any(n['tag'] == 'li' and 'budget_max' in n['text'] for n in nodes)   # the reason is in the data-gaps list


def test_page_ko_title_kernel_chip_and_max_width(monkeypatch):
    nodes, _ = _ko_page(monkeypatch)
    head = next(n for n in nodes if n['cls'] == 'ko-head')['text']
    assert head.startswith('Kernel Optimizer (KO)optimizing: kern'), head
    assert 'Tuning run' not in head
    chip = next(n for n in nodes if n['cls'] == 'ko-kn' and 'perf-workflow' in n['anc'])
    assert chip['text'] == 'optimizing: kern'
    assert next(n for n in nodes if n['cls'] == 'ko-hr')['text'].startswith('run r8 · h1')
    page = _PAGE.read_text(encoding='utf-8')
    assert '#perf-workflow{max-width:1100px}' in page and '.pf-stepper{display:flex;margin:10px 0 4px;max-width:1100px}' in page
    assert '#perf-workflow.ko-wide{max-width:none}' in page          # the dashboard box lifts the cap
    assert 'ko-wide' in next(n for n in nodes if n['id'] == 'perf-workflow')['cls'].split()


def test_page_ko_asm_kernels_only_rows(monkeypatch):
    # an asm block whose totals are null and whose spill_fill is null, with per-kernel rows, shows the rows
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    ip = _ip(root, td, rounds, _metrics())
    tu, wf, att = _ko_page_data()
    asm = {'dpas_count': None, 'send_count': None, 'mov_count': None, 'spill_fill': None,
           'kernels': [{'name': 'k1', 'dpas_count': 2, 'send_count': 3, 'mov_count': 4}]}
    tu['attempts'] = [dict(att, hw={'xve': None, 'stalls': None, 'asm': asm})]
    ip['open_round']['tuning'] = tu
    nodes = _render('pfProgress', {'inprogress': ip, 'metrics': _metrics(), 'steps': [], 'progress': None, 'workflow': wf})
    c = next(x for x in _ko_cards(nodes) if x['text'].startswith('Asm'))
    assert 'k1' in c['text'] and '2/3/4' in c['text'], c['text']


def test_page_ko_polish_budget_guard_unmeasured(monkeypatch):
    nodes = _ko_loop_page(monkeypatch)            # tries 3, kept 1, dropped 1, stage write, budget_max 8
    k2 = next(c for c in _ko_cards(nodes) if c['text'].startswith('Budget'))
    assert k2['text'].startswith('Budget1 / 8') and 'micro 1 · macro 0' in k2['text'], k2['text']   # attempts in the data / cap
    chip = next(n for n in nodes if n['cls'] == 'ko-chip active')
    assert 'attempt #1' in chip['text'] and 'used' not in chip['text'], chip['text']
    assert not any(n['cls'] == 'ko-k' for n in nodes)                 # the old KPI row is gone


def test_page_ko_guard_colour_and_not_measured(monkeypatch):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    ip = _ip(root, td, rounds, _metrics())
    tu, wf, att = _ko_page_data()
    ok8 = {'ok': True, 'cases': [{'name': 'c%d' % i, 'ok': True, 'latency_ms': 0.1, 'baseline_ms': 0.1, 'status': 'slower_warn'}
                                 for i in range(8)], 'missing': []}
    bad = {'ok': False, 'cases': [{'name': 'c', 'ok': False, 'latency_ms': 0.2, 'baseline_ms': 0.1, 'status': 'fail'}], 'missing': []}
    run = {'node': 2, 'change': 'run', 'speedup': None, 'kept': None, 'support': None}
    tu['attempts'] = [dict(att, node=0, support=ok8), dict(att, node=1, support=bad), run]
    wf['stages'].update(engine='done', write='active')
    ip['open_round']['tuning'] = tu
    nodes = _render('pfProgress', {'inprogress': ip, 'metrics': _metrics(), 'steps': [], 'progress': None, 'workflow': wf})
    gs = [n for n in nodes if n['cls'].startswith('ko-g ') and n['text'].startswith('guard')]
    assert [n['cls'] for n in gs] == ['ko-g bad', 'ko-g ok'], [(n['cls'], n['text']) for n in gs]   # newest first
    assert gs[1]['text'].startswith('guard 8/8 ok [') and any(n['cls'] == 'ko-gd' and 'slower_warn' in n['text'] for n in nodes)
    assert not any(n['cls'] == 'ko-gd' and 'guard 8/8' in n['text'] for n in nodes)
    assert any(n['cls'] == 'ko-g nr' and n['text'] == 'not measured yet' for n in nodes)


def test_page_ko_no_result_attempt_counts_finished(monkeypatch):
    _git(monkeypatch)
    root, td, rounds = _fx(_records_main())
    ip = _ip(root, td, rounds, _metrics())
    tu, wf, att = _ko_page_data()
    tu.update(budget_max=10)
    nxt = "the run writes budget_used only in the next node's design input; none after node 5"
    tu['attempts'] = [dict(att, node=1, kept=True, budget_used=1), dict(att, node=2, kept=False, budget_used=2, budget_written=2),
                      dict(att, node=3, kept=True, budget_used=3, budget_written=3),
                      dict(att, node=4, kept=None, speedup=None, support=None, budget_used=4, budget_written=4),
                      dict(att, node=5, kept=None, speedup=None, support=None, budget_used=5, budget_written=None,
                           budget_written_src=None, budget_written_reason=nxt)]
    wf.update(tries=5, kept=2, dropped=1)           # node 4 has no verify verdict, node 5 is the running one
    wf['stages'] = {k: 'pending' for k in perf_view._WF_STAGES}
    wf['stages'].update(accept='done', reference='done', propose='done', write='active')
    ip['open_round']['tuning'] = tu
    nodes = _render('pfProgress', {'inprogress': ip, 'metrics': _metrics(), 'steps': [], 'progress': None, 'workflow': wf})
    k2 = next(c for c in _ko_cards(nodes) if c['text'].startswith('Budget'))
    # node 5 is running: no next design input yet, so the run has written no budget after it (dash, reason as title)
    assert k2['text'].startswith('Budget— / 10') and 'micro 5 · macro 0' in k2['text'], k2['text']
    sn = [c[1] for c in _ko_sn(nodes)]                                  # one tree row per attempt: kept, drop, or no result (nr)
    assert sn == ['kept', 'drop', 'kept', 'nr', 'nr'], sn
    loop = next(n for n in nodes if n['cls'] == 'ko-loop')
    assert 'now attempt 5 / 10' in loop['text'], loop['text']
    assert 'earlier attempt' not in ' '.join(n['text'] for n in nodes)
    assert len([n for n in nodes if n['tag'] == 'details' and n['cls'] == 'ko-more']) == 1     # attempts list sits in one collapsed block
    assert len([n for n in nodes if n['cls'] == 'ko-att']) == 5          # every attempt of the data is listed


def test_page_ko_head_running_time(monkeypatch):
    nodes, _ = _ko_page(monkeypatch)
    head = next(n for n in nodes if n['cls'] == 'ko-head')['text']
    assert 'launched 05:32Z' in head and 'running ' in head and 'run r8' in head, head

