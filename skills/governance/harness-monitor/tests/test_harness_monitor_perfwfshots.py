# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Perf workflow view in real Chrome at 1600 px: the `perfwf_` row, the tuning-run line and the kernels table (V01).

`test_wfshots_e2e` runs nineteen shots (`wf-multi-round`, `wf-stop-no-gain`, `wf-stop-goal`, `wf-absent`, `wf-remote`,
`wf-before-round`, `wf-attempt-propose`, `wf-attempt-test`, `wf-attempt-kept`, `wf-attempt-dropped`, `wf-tree`, `wf-kv-compute`, `wf-kv-fused`, `wf-kv-moe-mem`, `wf-r4-compute`, `wf-r4-memory`, `wf-r4-fused`, `wf-r4-moe`, `wf-maxnote`).
The five attempt-state shots also print `WFSTATE <name> current= keep= note=`. Each shot is: `perf_fixtures.build_full` task -> `server.State.collect_once` snapshot ->
`perf_layout.check` (dom_probe, width 1600) -> asserts (every KO run of the snapshot has one page block with its kernel
panel, kernel roofline and tree: `KO-VIEWS <name> runs= blocks=`) -> `WFSHOT <name> ...` -> PNG through the chrome-headless-shot skill
(`shot.py`; this file never starts Chrome itself) -> `SHOT <name> bytes= path=`. PNGs go to env `PERF_SHOTS_OUT` (default:
the pytest tmp dir). The end prints `WFSHOTS-DONE 19`.
The five KO dashboards also print `KO-DASH` and one `KO-FRAME` per slider step (`ko-frame-<name>-kNN`, 1600 x 1000, counted apart:
`WFFRAMES-DONE <20 + the dashboards with an Integration step>`); the real-run test prints `KO-REAL-DASH` and `KO-REAL-FRAMES` per run.
`test_ko_real_run_shot` is opt-in: env `KO_REAL_RUN_TASK` names a task dir that holds a KO run; unset it prints
`SKIP: KO_REAL_RUN_TASK not set` and returns; set it runs the collector on that task and shoots `ko-real` (`REALSHOT-DONE`).
`test_wfshots_control` proves the checker sees an injected overlap (`WFSHOT-CONTROL svg-wf svg_overlap=1`).

Gate: the epicshots gate verbatim (Chrome installed, `LAIATH_HEADLESS_SHOT` naming the skill), same two `SKIP:` prints.

Bounds: nineteen shots (one `shot.py`, `subprocess.run(..., timeout=120)`, and one `dom_probe` each) and one control (one
`dom_probe`, own 90 s timeout and two attempts); no loop spawns anything else.
"""
import copy
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import llm_backend  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_layout  # noqa: E402
import server  # noqa: E402
from test_harness_monitor_perfshots import TAIL, _check, _clean, _freq_csv, _gate, _mkdir, _render, _shot  # noqa: E402
from test_harness_monitor_perfwf import BANNED  # noqa: E402

# Each KO dashboard whose slider carries a sweep step (`data-sweep`) is moved to that step so the drawer shows the sweep.
SWEEP_JS = ("document.querySelectorAll('input.ko-scrub').forEach(function(s){var k=s.getAttribute('data-sweep');"
            "if(k){s.value=k;s.dispatchEvent(new Event('input',{bubbles:true}));}});")
# Step frames: copy of the rendered page whose script shows one dashboard alone, at the step named by `?kor=<run>&kok=<k>`.
FRAME_JS = r"""<script>setTimeout(function(){var q=new URLSearchParams(location.search),rid=q.get('kor'),k=q.get('kok')||'0';
var ds=[].slice.call(document.querySelectorAll('.ko-dash')),d=ds.filter(function(x){return x.getAttribute('data-run')===rid;})[0]||ds[0];
if(!d)return;var sl=d.querySelector('input.ko-scrub');sl.value=k;sl.dispatchEvent(new Event('input',{bubbles:true}));
var w=document.createElement('div');w.style.cssText='width:1560px;margin:8px auto';document.body.textContent='';w.appendChild(d);document.body.appendChild(w);},300);</script>"""

NOTE30 = 'tuning note of thirty chars ok'  # 30 chars
SKILL160 = 'skills/kernel/' + 'very-long-skill-directory-name/' * 4 + 'x' * 13 + '/SKILL.md'  # 160 chars


def _collect_full(root, name):
    """perf_fixtures.build_full(name) + freq CSV -> collect once -> (snapshot path, snapshot dict)."""
    base = root / name
    child = perf_fixtures.build_full(base / 'tree', name)
    _freq_csv(child, 0.0)
    out = base / 'out'
    out.mkdir(parents=True, exist_ok=True)
    llm_backend._PREV.clear()
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                            '--task-dir', str(child), '--home', str(base / 'home'),
                                            '--laiath', str(base / 'laiath'),
                                            '--projects-dir', str(_mkdir(base / 'projects'))]))
    state.collect_once()
    path = out / 'snapshot.json'
    return path, json.loads(path.read_text(encoding='utf-8'))


def _node(snap, nid):
    return next((n for n in snap['flow']['nodes'] if n.get('id') == nid), None)


def _maxnote(snap):
    s = copy.deepcopy(snap)
    for n in s['flow']['nodes']:
        if str(n.get('id', '')).startswith('perfwf_'):
            n['note'] = NOTE30
    runs = s['perf']['kernels']['runs']
    skills = next(a['skills'] for r in runs for a in r['attempts'] if a.get('skills'))
    skills[0] = SKILL160
    return s


def _labels_ok(name, labels):
    bad = [f'{k}={v!r}' for k, v in labels.items()
           if not v or len(v) > 16 or set(re.findall(r'[a-z]+', v.lower())) & set(BANNED)]
    _check(not bad, f'{name}: labels not short/plain: {bad}')


def _views_ok(name, snap, r):
    """Every KO run the snapshot holds (the workflow run when present, each `kernels.runs[]` entry) has one page block
    with its run id, its kernel panel and its kernel roofline card (and its attempt tree when it has attempts): the
    Now Panel full view or a `details.ko-run` block. A run rendered nowhere fails. Returns the run ids checked."""
    wf = snap['perf'].get('workflow') or {}
    runs = ([wf] if wf.get('present') is True else []) + list((snap['perf'].get('kernels') or {}).get('runs') or [])
    ids = []
    for v in runs:
        rid = v.get('run_id')
        if rid is None or rid in ids:
            continue
        ids.append(rid)
        want = ['Kernel panel:', 'Kernel roofline'] + (['Attempt tree'] if v.get('attempts') else [])
        hit = [t for t in r['koviews'] if str(rid) in t and all(w in t for w in want)]
        _check(hit, f'{name}: run {rid} has no page block with {want} (views {len(r["koviews"])})')
    print(f'KO-VIEWS {name} runs={len(ids)} blocks={len(r["koviews"])}', flush=True)
    return ids


def _wf_shot(name, snap, work, out_root, js=''):
    r = perf_layout.check(snap, work / name / 'probe', name, js=js)
    _clean(name, r)
    _views_ok(name, snap, r)
    _check(r['lane'] == 6, f'{name}: lane={r["lane"]}, want 6 g[data-id^=perf_] nodes')
    _labels_ok(name, r['labels'])
    _check(r['titles'] == r['lane'] + r['wf_lane'], f'{name}: titles={r["titles"]} want {r["lane"] + r["wf_lane"]}')
    _check(r['sperf_bottom'] > r['sperf_top'] >= 0, f'{name}: #s-perf rect {r["sperf_top"]}..{r["sperf_bottom"]}')
    cur = next((i for i in r['running'] if i.startswith('perfwf_')), 'none')
    print(f'WFSHOT {name} lane={r["lane"]} wf_lane={r["wf_lane"]} cur={cur} labels_ok=1 titles={r["titles"]} '
          f'krows={r["krows"]} {TAIL}', flush=True)
    use = work / name / 'snap.json'
    use.parent.mkdir(parents=True, exist_ok=True)
    use.write_text(json.dumps(snap), encoding='utf-8')
    static = work / name / 'static' / 'index.html'
    _render(use, static)
    _shot(name, static.resolve().as_uri(), out_root, max(r['sperf_bottom'], r['flow_bottom']))
    return r


def _tuning(snap):
    """The workflow run view the Now Panel dashboard renders (open round tuning, else perf.workflow)."""
    ip = snap['perf'].get('inprogress') or {}
    return ((ip.get('open_round') or {}).get('tuning')) or (snap['perf'].get('workflow') or {})


def _isint(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _best_after_last(atts):
    """The best node after the last attempt step: the new_best node of the last attempt, else its best_then, else 0."""
    if not atts:
        return 0
    a = atts[-1]
    b = a['node'] if a.get('verdict') == 'new_best' else a.get('best_then')
    return b if _isint(b) else 0


def _best_of(tu):
    """The node the Integration step shows: the run's best_node when an int, else the last-step best."""
    atts = sorted(tu.get('attempts') or [], key=lambda a: a['node'])
    return tu['best_node'] if _isint(tu.get('best_node')) else _best_after_last(atts)


def _has_int(tu):
    """The scrubber ends with an Integration step when the run has an integration output or its last attempt is not the best node."""
    atts = sorted(tu.get('attempts') or [], key=lambda a: a['node'])
    return bool((tu.get('output_card') or {}).get('present')) or bool(atts and atts[-1]['node'] != _best_of(tu))


_HERO_LAST = {}  # dashboard name -> the pass tokens of its last hero check
_INT_NAMES = []  # fixture dashboards with an Integration step, filled by _step_check


def _dash(name, snap, r):
    """The workflow dashboard is a 2 column grid, its slider walks 0..len(attempts) (+1 with an Integration step), and no card holds a reason sentence."""
    tu = _tuning(snap)
    n = len(tu.get('attempts') or [])
    d = next((x for x in r['kodash'] if x['run'] == str(tu.get('run_id'))), None)
    _check(d is not None, f'{name}: no .ko-dash for run {tu.get("run_id")} (dashes {[x["run"] for x in r["kodash"]]})')
    _check(d['cols'] == 2, f'{name}: ko-grid cols={d["cols"]}, want 2')
    _check(d['max'] == n + _has_int(tu) and d['nodes_max'] == n and d['nodes_0'] == 0,
           f'{name}: scrub nodes_0={d["nodes_0"]} nodes_max={d["nodes_max"]} max={d["max"]} attempts={n}')
    _check(d['cardbad'] == 0, f'{name}: cardbad={d["cardbad"]}, want 0')
    print(f'KO-DASH {name} cols=2 scrub={d["nodes_0"]}/{d["nodes_max"]}/{d["max"]} cardbad=0', flush=True)
    # the expected lane count reads the workflow view, not the open-round tuning the page draws
    _step_check(name, 'KO-STEP', tu, r, tu.get('run_id'), bud_expect=(name == 'wf-r4-compute'),
                wf_cb=(snap['perf'].get('workflow') or {}).get('case_base') or [])
    _layout_check('KO-LAYOUT', name, tu, r, tu.get('run_id'))
    return d


_CFG_MODES = {'diff': 0, 'same': 0, 'full': 0}


def _jd(v):
    """JSON text as the page's JSON.stringify writes it: a float equal to an int reads as the int."""
    if isinstance(v, float) and v == int(v):
        v = int(v)
    return json.dumps(v)


def _cfg_expect(atts, k, best):
    """The config row mode the page must show at step k: (mode, value or ordered key list), or ('absent', None).
    The step after the last attempt (the Integration step) shows the best attempt."""
    if k == len(atts) + 1:
        a = next((x for x in atts if x.get('node') == best), None)
        if best == 0 or a is None:
            return 'absent', None
    else:
        a = atts[k - 1]
    f = next((x for x in a.get('facts') or [] if x.get('label') == 'config'), None)
    if f is None:
        return 'absent', None
    b = next((x for x in atts if x.get('node') == a.get('base')), None) if isinstance(a.get('base'), int) else None
    o, q = a.get('config'), (b or {}).get('config')
    if not (isinstance(o, dict) and isinstance(q, dict)):
        return 'full', str(f['value'])
    keys = [x for x in o if x not in q or _jd(o[x]) != _jd(q[x])]
    dropped = [x for x in q if x not in o]
    if keys:
        return 'diff', keys
    if dropped:
        return 'same', '%d keys dropped vs #%s' % (len(dropped), a['base'])
    return 'same', 'same as #%s' % a['base']


def _layout_check(label, name, tu, r, rid):
    """Layout of one dashboard at the last step (clip and tick facts also at step 0): height, framed agents panel with six
    equal boxes, loop and pill, big centred KPI numbers, input contract first in the bottom row, no all-absent card, no
    clipped SVG text, tree icons with a legend, five measurement rows, facts without a cut value, no overlapping ticks."""
    d = next((x for x in r['kolay'] if x['run'] == str(rid)), None)
    _check(d is not None, f'{label} {name}: no kolay probe for run {rid} (runs {[x["run"] for x in r["kolay"]]})')
    _check(d['h'] <= 1000, f'{label} {name}: dash height {d["h"]} px, want <= 1000')
    ag = d['agp']
    _check(ag['framed'] and ag['boxes'] == 6 and ag['eqw'] and ag['loop'] and ag['pill'], f'{label} {name}: agents panel {ag}')
    _check(len(d['kpi']) == 4 and all(k['ring'] or (k['fs'] >= 32 and k['dx'] <= 4) for k in d['kpi']), f'{label} {name}: kpi cards {d["kpi"]}')
    _check(d['ic'] is True, f'{label} {name}: input contract is not the first card of the bottom row')
    _check(d['absentfull'] == 0, f'{label} {name}: {d["absentfull"]} drawn cards hold only absent values')
    _check(d['svgclip'] == 0 and d['tmclip'] == 0 and d['svgclip0'] == 0 and d['tmclip0'] == 0,
           f'{label} {name}: svgclip={d["svgclip"]} tmclip={d["tmclip"]} (step 0: {d["svgclip0"]} {d["tmclip0"]})')
    atts = tu.get('attempts') or []

    def has_icon_field(a):
        hw = a.get('hw') if isinstance(a.get('hw'), dict) else {}
        return (a.get('node_type') == 'sweep' or a.get('unmeasured') is True or a.get('revisit') is True
                or any(hw.get(k) is not None for k in ('asm', 'stalls', 'xve')))
    want_icons = any(has_icon_field(a) for a in atts)
    _check((d['icons'] > 0 and d['legend'] is True) if want_icons else d['icons'] == 0,
           f'{label} {name}: icons={d["icons"]} legend={d["legend"]} (run has icon fields: {want_icons})')
    _check(d['meas'] == 5, f'{label} {name}: measurement rows {d["meas"]}, want 5')
    _check(d['factcut'] == 0, f'{label} {name}: {d["factcut"]} facts cells end with an ellipsis')
    _check(not {'absent', 'class from', 'tunables'} & set(d['factrows']) and d['factdash'] == 0,
           f'{label} {name}: fact rows {d["factrows"]} (dash cells {d["factdash"]}), want no absent / class from / tunables row and no key=—')
    fu = (tu.get('kernel_view') or {}).get('fused')
    if isinstance(fu, dict):
        _check(bool(d.get('fused')), f'{label} {name}: fused kernel data but no fused hero timeline')
        nst = sum(1 for x in fu.get('stages') or [] if _isnum(x.get('device_ms')))
        hf = d['fused']
        _check(hf['ticks'] >= 4 and hf['names'] == nst and hf['legend'] == nst,
               f'{label} {name}: fused hero ticks={hf["ticks"]} names={hf["names"]} legend={hf["legend"]}, want ticks >= 4 and names = legend = {nst}')
        if label == 'KO-LAYOUT' and name == 'wf-r4-fused':
            print(f'KO-FUSED {name} ticks={hf["ticks"]} names={hf["names"]} legend={hf["legend"]}', flush=True)
    else:
        _check(not d.get('fused'), f'{label} {name}: a fused hero is drawn without fused kernel data')
    _check(d['tickov'] == 0 and d['tickov0'] == 0, f'{label} {name}: overlapping tick labels {d["tickov"]} (step 0: {d["tickov0"]})')
    _check(d['ring']['fit'] is True, f'{label} {name}: ring text does not fit the ring hole {d["ring"]}')
    rows = d['tree']
    xs = {}
    seen_base = set()
    for t in rows:
        n, b, x = t['n'], t['b'], t['x']
        if b is None or b not in xs:
            want = 18
        elif b not in seen_base:
            want = xs[b]
            seen_base.add(b)
        else:
            want = min(xs[b] + 16, 18 + 6 * 16)
        _check(x is not None and abs(x - want) <= 0.5, f'{label} {name}: tree row {n} (base {b}) x={x}, want {want}')
        xs[n] = x
    _check(d['cn'] == sum(1 for t in rows if t['b'] is not None and t['b'] in xs), f'{label} {name}: {d["cn"]} connectors for tree {rows}')
    chain = all(a.get('base') == (atts[i - 1].get('node') if i else 0) for i, a in enumerate(atts))
    lv = len({t['x'] for t in rows})
    _check(not (chain and atts) or lv == 1, f'{label} {name}: a linear chain drew {lv} tree columns')
    _check(d['ttl']['ok'] == d['ttl']['n'] and d['ttl']['n'] >= 9, f'{label} {name}: accent titles {d["ttl"]}')
    oc = d['occ']
    _check(oc['border'] and oc['rows'] == 6 and oc['empty'] == 0, f'{label} {name}: output card {oc}')
    _check(d['ico'] == 0, f'{label} {name}: {d["ico"]} tree rows with icons out of order')
    for c in d['cfg']:
        mode, want = _cfg_expect(atts, c['k'], _best_of(tu))
        if mode == 'absent':
            _check(c['t'] is None, f'{label} {name}: step {c["k"]} shows a config row {c["t"]!r} but the attempt has no config fact')
            continue
        _check(c['t'] is not None, f'{label} {name}: step {c["k"]} lacks the config row')
        if mode == 'diff':
            got = [tok.split('=')[0] for tok in re.sub(r' \(\+\d+ dropped\)$', '', c['t']).split(' · ')]
            _check(got == want, f'{label} {name}: step {c["k"]} config keys {got}, want {want}')
        else:
            _check(c['t'] == want, f'{label} {name}: step {c["k"]} config {c["t"]!r}, want {want!r}')
        _CFG_MODES[mode] += 1
    print(f'{label} {name} h={d["h"]} agp=ok kpi=ok ic=ok clip=0 icons=ok meas=ok facts=ok ticks=ok ring=ok peak=ok tree=ok lv={lv} ttl=ok occ=ok cfg=ok hero=ok', flush=True)


def _num_txt(v):
    """The page's budget number format: one decimal, a trailing `.0` removed."""
    return f'{v:.1f}'.removesuffix('.0')


def _trace_budget(task, rid, node):
    """Independent of perf_view: the `budget_used` a real run wrote after `node`, read from the design agent input whose
    sibling output names node + 1 (number, or the `a` of an `a/b` string). (found, value); found is False without a trace dir."""
    dirs = [d for d in Path(task).rglob('trace') if d.is_dir() and d.parent.name == str(rid)]
    if not dirs:
        return False, None
    for f in sorted(dirs[0].glob('*_design_agent_output.json')):
        try:
            o = json.loads(f.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        nid = o.get('node_id', (o.get('output') or {}).get('node_id') if isinstance(o.get('output'), dict) else None)
        if nid != node + 1:
            continue
        inp = f.with_name(f.name.replace('_output.json', '_input.json'))
        if not inp.is_file():
            return True, None
        d = json.loads(inp.read_text(encoding='utf-8'))
        v = d.get('budget_used', (d.get('inputs') or {}).get('budget_used') if isinstance(d.get('inputs'), dict) else None)
        if isinstance(v, str):
            m = re.match(r'\s*(-?\d+(?:\.\d+)?)\s*/', v)
            v = float(m.group(1)) if m else None
        return True, (v if isinstance(v, (int, float)) and not isinstance(v, bool) else None)
    return True, None


def _plateaus(atts, k):
    """Run lengths (>= 3) of consecutive rejected attempts among attempts 1..k in node order."""
    out, run = [], 0
    for a in atts[:k] + [{'kept': True}]:
        if a.get('kept') is False:
            run += 1
            continue
        if run >= 3:
            out.append(run)
        run = 0
    return out


def _step_check(name, label, tu, r, rid, bud_expect=False, real_task=None, wf_cb=None):
    """Step state of one dashboard: at every scrubber step the page shows only nodes 0..k (best halo and chain from the
    data's best_then / verdict, one newest row, one glowing agent, the output contract only at the last step)."""
    atts = sorted(tu.get('attempts') or [], key=lambda a: a['node'])
    d = next((x for x in r['kostep'] if x['run'] == str(rid)), None)
    _check(d is not None, f'ko-step {name}: no kostep probe for run {rid}')
    mx = d['max']
    by = {s['k']: s for s in d['steps']}
    has_int = _has_int(tu)
    B = _best_of(tu)
    n = len(atts)
    _check(mx == n + has_int and (d['int'] == str(mx)) == has_int and 0 in by and mx in by, f'ko-step {name}: steps {sorted(by)} max {mx} attempts {n} int {d["int"]!r}')

    def best_at(k):
        if k == 0:
            return 0
        if k > n:
            return B
        a = atts[k - 1]
        b = a['node'] if a.get('verdict') == 'new_best' else a.get('best_then')
        return b if isinstance(b, int) and not isinstance(b, bool) else 0

    def chain_at(k):
        base = {x['node']: (x.get('base') if isinstance(x.get('base'), int) else 0) for x in atts[:k]}
        ch, i = {0}, best_at(k)
        while i > 0 and i not in ch and i in base:
            ch.add(i)
            i = base[i]
        return {str(x) for x in ch}

    oc = tu.get('output_card') or {}
    has_agents = bool(tu.get('agents'))
    for k, st in sorted(by.items()):
        _check(st['halo'] == str(best_at(k)), f'ko-step {name} k={k}: halo {st["halo"]} want {best_at(k)}')
        _check(set(st['best']) <= chain_at(k), f'ko-step {name} k={k}: best rows {st["best"]} want within {sorted(chain_at(k))}')
        is_int = has_int and k == mx
        want = ([str(B)] if B > 0 else []) if is_int else ([str(atts[k - 1]['node'])] if k else [])
        _check(st['newest'] == want, f'ko-step {name} k={k}: newest {st["newest"]} want {want}')
        if k < mx:
            _check(st['oc'] == 0, f'ko-step {name} k={k}: output contract rows {st["oc"]} want 0')
        elif oc.get('present'):
            _check(st['oc'] > 0, f'ko-step {name} k={k}: output contract rows {st["oc"]} want > 0')
        if has_agents and not is_int:
            _check(len(st['agon']) == 1, f'ko-step {name} k={k}: glowing agents {st["agon"]} want exactly one')
            if k == 0:
                _check(st['agon'] == ['benchmark'], f'ko-step {name} k=0: glowing agents {st["agon"]} want [benchmark]')
        if has_agents and 0 <= k <= n:
            # the base step and every attempt step draw one agents pill, a node without a measurement included
            _check(st['pill'] == 1, f'ko-step {name} k={k}: pills {st["pill"]} want 1')
        _check(isinstance(st.get('h'), int) and st['h'] <= 1000, f'ko-step {name} k={k}: dash height {st.get("h")} want <= 1000')
        _fill_checks(name, k, st, tu, atts, n, is_int, real_task, rid)
        _hero_check(name, k, st, tu, atts, best_at, is_int, wf_cb)
        _frame_check(name, k, st, tu)
        if has_agents:
            _agents_check(name, k, mx, st, tu, atts)
        want_oc = 1 if k == mx and ('output_card' in tu or 'contract_card' in tu) else 0
        _check(st['occ'] == want_oc, f'ko-step {name} k={k}: output contract cards {st["occ"]} want {want_oc}')
        _check(abs(st['rcol']) <= 16, f'ko-step {name} k={k}: right column ends {st["rcol"]} px from the left column, want within 16')
        _check(st['stray'] == [], f'ko-step {name} k={k}: stray labels {st["stray"]}')
        if k < mx:
            _check(st['octr'] == '', f'ko-step {name} k={k}: tree size line {st["octr"]!r} before the last step')
        elif st['occ']:
            seen_b, nbr = set(), 0
            for a in atts:
                b = a.get('base')
                if _isint(b) and (b == 0 or any(x['node'] == b for x in atts)):
                    if b in seen_b:
                        nbr += 1
                    seen_b.add(b)
            want_tr = f'tree {n + 1} nodes · {nbr} ' + ('branch' if nbr == 1 else 'branches')
            _check(st['octr'] == want_tr, f'ko-step {name} k={k}: tree size line {st["octr"]!r} want {want_tr!r}')
        if is_int:
            _int_step_check(name, st, tu, atts, B, has_agents)
    last = by[mx]
    _check(all(x == 'rgb(229, 83, 75)' for x in last['rejstroke']), f'ko-step {name} k={mx}: reject stroke {last["rejstroke"]}')
    nrej = sum(1 for a in atts if a.get('kept') is False)
    _check(not nrej or last['rejstroke'], f'ko-step {name} k={mx}: {nrej} rejected attempts but no red row')
    if bud_expect:
        # the scenario shows both a number and a dash among its steps, so the value path and the reason path render
        buds = [st['bud'] for st in by.values()]
        _check(any(re.match(r'^\d', b or '') for b in buds) and any((b or '').startswith('—') for b in buds), f'ko-step {name}: budget texts {buds}')
    print(f'{label} {name} steps={len(by)} halo=ok newest=ok oc=ok agon=ok int={int(has_int)} pill=ok ag=ok agpre=ok oc0=ok ocn=ok rcol=ok stray=ok '
          f'fill=ok hgap=ok plat=ok vtext=ok pclip=0 bud=ok mem=ok rvh=ok rej={len(last["rejstroke"])}', flush=True)
    hl = _HERO_LAST.pop(name, None) or ''
    print(f'{"KO-REAL-HERO" if label == "KO-REAL-STEP" else "KO-HERO"} {name} {hl}', flush=True)
    moe_run = 'moe' in ((tu.get('kernel_view') or {}).get('classes') or [])
    print(f'{"KO-REAL-FRAME" if label == "KO-REAL-STEP" else "KO-FRAME"} {name} facts=in kgap=ok wide=ok exp1={"ok" if moe_run else "none"} pillall=ok ttlk=ok', flush=True)
    if has_int:
        if label == 'KO-STEP':
            _INT_NAMES.append(name)
        print(f'{label.replace("STEP", "INT")} {name} best=#{B} cap=ok kpi=ok', flush=True)


def _fill_checks(name, k, st, tu, atts, n, is_int, real_task, rid):
    """Frame fill, free height, plateau bracket, verdict wording, written budget, node count and revisit halo of one step."""
    ctx = f'ko-step {name} k={k}'
    _check(920 <= st['h'] <= 1000, f'{ctx}: dash height {st["h"]} want 920..1000')
    _check(st['hfree'] <= 24, f'{ctx}: free band {st["hfree"]} px in the hero or a column, want <= 24')
    _check(st['tfree'] <= 24 or st['rh'] == 48, f'{ctx}: free band {st["tfree"]} px under the tree at row pitch {st["rh"]}, want <= 24 unless 48')
    runs = _plateaus(atts, min(k, n))
    want_pl = [f'plateau {x} tries, no gain' for x in runs]
    _check([x['t'] for x in st['plat']] == want_pl, f'{ctx}: plateau texts {[x["t"] for x in st["plat"]]} want {want_pl}')
    _check(all(x['s'] == 'rgb(232, 163, 23)' for x in st['plat']), f'{ctx}: plateau strokes {[x["s"] for x in st["plat"]]} want amber')
    a = atts[k - 1] if 1 <= k <= n else None
    if a is not None:
        phrase = a.get('verdict_phrase') or '—'
        corr = {True: 'correct ✓', False: 'correct ✗'}.get(a.get('correct'), 'correct —')
        ms = f'{a["optimized_ms"]:.3f}' if _isnum(a.get('optimized_ms')) else '—'
        if tu.get('agents'):
            want_pv = f'{corr} · {ms} ms · {phrase}' if ms != '—' else f'{corr} · — · {phrase}'
            _check(st['pv'] == want_pv, f'{ctx}: pill {st["pv"]!r} want {want_pv!r}')
        _check(st['cvd'] == phrase, f'{ctx}: caption verdict {st["cvd"]!r} want {phrase!r}')
    _check(st['pclip'] == 0, f'{ctx}: {st["pclip"]} clipped pill or verdict texts')
    # the written budget: the attempt shown (the base at step 0, the last attempt at the Integration step)
    src = tu.get('base_step') or {} if k == 0 or (is_int and not atts) else (atts[-1] if is_int else atts[k - 1])
    val = src.get('budget_written')
    if real_task:
        node = 0 if k == 0 else (atts[-1]['node'] if is_int else atts[k - 1]['node'])
        found, tv = _trace_budget(real_task, rid, node)
        if found:
            val = tv
    cap = tu.get('budget_max')
    want_b = f'{_num_txt(val) if _isnum(val) else "—"} / {cap if cap is not None else "—"}'
    _check(st['bud'] == want_b, f'{ctx}: budget {st["bud"]!r} want {want_b!r}')
    want_m = f'{min(k, n) + 1} nodes in memory'
    _check(st['mem'] == want_m, f'{ctx}: memory line {st["mem"]!r} want {want_m!r}')
    # the halo sits on the revisited base at an attempt step only
    rendered = a is not None and _isint(a.get('base')) and (a['base'] == 0 or any(x['node'] == a['base'] for x in atts[:k - 1]))
    want_rv = (1, str(a['base'])) if rendered and a.get('revisit') is True else (0, None)
    got_rv = (st['rvh']['n'], st['rvh']['node'] if st['rvh']['n'] else None)
    _check(got_rv == want_rv, f'{ctx}: revisit halo {got_rv} want {want_rv}')


def _frame_check(name, k, st, tu):
    """KO-FRAME: the kernel panel is one box across the left column. The facts table sits inside the hero (no kernel row), the
    hero ends within 24 px of the tree box, the chart fills the width the side column leaves, the expert line is one row
    with its dash beside the label, and the title carries the kernel name (or a dash with its reason)."""
    ctx = f'ko-frame {name} k={k}'
    f = st['koframe']
    _check(f['fout'] == 0 and f['hrowc'] == 1 and f['kth'] == 0,
           f'{ctx}: facts tables outside the hero {f["fout"]}, hero row children {f["hrowc"]}, kernel fact rows {f["kth"]}, want 0, 1, 0')
    _check(0 <= f['kgap'] <= 24, f'{ctx}: gap between the hero and the tree box {f["kgap"]} px, want 0..24')
    _check(f['wide'] <= 24, f'{ctx}: {f["wide"]} px of the hero width are empty, want <= 24')
    if f['side'] and not f['sin']:
        _check(f['sw'] >= 0.5, f'{ctx}: chart width is {f["sw"]} of the hero width with a side column, want >= 0.5')
        _check(f['sb'] is not None and -24 <= f['sb'] <= 24,
               f'{ctx}: side column content ends {f["sb"]} px from the chart bottom, want within 24 px')
    if f['sin']:
        _check(f['sw'] >= 0.9, f'{ctx}: chart width is {f["sw"]} of the hero width with a side line, want >= 0.9')
        _check(f['stop'] is not None and f['stop'] >= 0,
               f'{ctx}: compact side line starts {f["stop"]} px below the chart bottom, want >= 0')
    if not f['side']:
        _check(f['sw'] >= 0.9, f'{ctx}: chart width is {f["sw"]} of the hero width with no side column, want >= 0.9')
    invis = ('none', 'rgba(0, 0, 0, 0)')
    for it in f['lgd']:
        _check(it['bw'] >= 8 and (it['f'] not in invis or (it['s'] not in invis and it['w'] > 0)),
               f'{ctx}: legend item {it["t"]!r} has no visible swatch (fill {it["f"]}, stroke {it["s"]}, width {it["w"]})')
    if f['lgd']:
        bs = [it for it in f['lgd'] if it['t'] == 'best so far']
        _check(len(bs) == 1 and bs[0]['f'] in invis and (f['ghs'] is None or bs[0]['s'] == f['ghs']),
               f'{ctx}: best-so-far legend swatch {bs}, want one outline item matching the ghost stroke {f["ghs"]}')
    kv = tu.get('kernel_view') or {}
    if 'moe' in (kv.get('classes') or []):
        e = f['exp']
        _check(e is not None and e['lines'] == 1 and e['dx'] is not None and 0 <= e['dx'] <= 16,
               f'{ctx}: expert line {e}, want one row and the dash 0..16 px after the label')
    else:
        _check(f['exp'] is None, f'{ctx}: expert line {f["exp"]} on a run without the moe class')
    _check(f['kt'].startswith('Kernel panel: '), f'{ctx}: title {f["kt"]!r}')
    name_ = (kv.get('kernel') or {}).get('name')
    if isinstance(name_, str) and name_:
        _check(f['kn'] == name_, f'{ctx}: title kernel name {f["kn"]!r} want {name_!r}')
    else:
        _check(f['kn'] is None and '—' in f['kt'], f'{ctx}: title {f["kt"]!r} want a dash for the missing kernel name')


def _hero_check(name, k, st, tu, atts, best_at, is_int, wf_cb=None):
    """KO-HERO: the kernel hero of one step. A fused run keeps its stage timeline; every other run draws one lane per shape
    case (focus first, at most 8) on one shared axis, with the base bar, the node bar, the best-so-far ghost and the kernel
    floor, plus the side column (config diff, sweep strip, asm row). Expected values are computed from the snapshot."""
    ctx = f'ko-hero {name} k={k}'
    h = st['kohero']
    _check(h['roof'] == 0, f'{ctx}: {h["roof"]} roofline plots or bar rows are still drawn')
    kv = tu.get('kernel_view') or {}
    classes = kv.get('classes') or []
    _check((h['exp'] != '') == ('moe' in classes), f'{ctx}: expert line {h["exp"]!r} for classes {classes}')
    if 'moe' in classes:
        _check(h['exp'] == 'expert load · core raster · K-loop pipeline—', f'{ctx}: expert line {h["exp"]!r} want the three-part label then one dash')
    if isinstance(kv.get('fused'), dict):
        _check(h['tl'] and h['lanes'] is None, f'{ctx}: fused run must keep its timeline and draw no lanes (tl={h["tl"]})')
        _HERO_LAST[name] = 'class=fused roof0=ok moe1=ok'
        return
    _check(not h['tl'], f'{ctx}: a stage timeline is drawn without fused data')
    kr = tu.get('kernel_roofline') or {}
    base = tu.get('baseline_ms') if _isnum(tu.get('baseline_ms')) else tu.get('base_ms') if _isnum(tu.get('base_ms')) else None
    cb = tu.get('case_base') or []
    wcb = wf_cb if wf_cb is not None else cb
    _check(wcb == cb, f'{ctx}: the page draws case_base {[c.get("name") for c in cb]} but the workflow view has {[c.get("name") for c in wcb]}')
    cb = wcb
    if not _isnum(base) and not cb and not any(_isnum(x.get('optimized_ms')) for x in atts):
        _check(h['lanes'] is None, f'{ctx}: lanes drawn for a run with no time and no case')
        return
    a = (next((x for x in atts if x['node'] == best_at(k)), None) if is_int else (atts[k - 1] if 1 <= k <= len(atts) else None))
    gb = next((x for x in atts if x['node'] == best_at(k - 1)), None) if k >= 2 and best_at(k - 1) else None

    def case_of(x, nm):
        return next((c for c in ((x or {}).get('support') or {}).get('cases') or [] if c.get('name') == nm), None)
    floor0 = kr.get('roofline_ms') if kr.get('present') and _isnum(kr.get('roofline_ms')) else None
    rows = [dict(c='focus', base=base, floor=floor0, node=a.get('optimized_ms') if a else None, st=None, ghost=gb.get('optimized_ms') if gb else None)]
    for c in cb:
        sc, gc = (case_of(a, c['name']) if a else None), case_of(gb, c['name'])
        rows.append(dict(c=c['name'], base=c.get('base_ms'), floor=c.get('floor_ms'), node=(sc or {}).get('latency_ms'),
                         st=(sc or {}).get('status'), ghost=(gc or {}).get('latency_ms')))
    rows = rows[:8]
    got = h['lanes']
    _check(got is not None and [x['c'] for x in got] == [x['c'] for x in rows], f'{ctx}: lanes {[x["c"] for x in got or []]} want {[x["c"] for x in rows]}')
    mem = 'memory' in classes and 'compute' not in classes
    maxes = []
    for w, g in zip(rows, got):
        node_ok = a is not None and _isnum(w['node'])
        nb = 'none' if not node_ok else 'best' if (is_int or a.get('verdict') == 'new_best') else 'rej' if a.get('kept') is False else 'kept'
        meas = w['node'] if _isnum(w['node']) else w['base']
        fa = _isnum(w['floor']) and _isnum(meas) and w['floor'] > meas
        glow = a is not None and ((_isnum(w['node']) and _isnum(w['base']) and w['node'] > w['base']) if w['c'] == 'focus'
                                  else isinstance(w['st'], str) and w['st'].startswith('slower'))
        has_f = _isnum(w['floor']) and w['floor'] > 0
        _check(g['nb'] == nb and g['fa'] == ('1' if fa else '0') and g['glow'] == bool(glow),
               f'{ctx} lane {w["c"]}: nb={g["nb"]} fa={g["fa"]} glow={g["glow"]} want {nb} {int(fa)} {bool(glow)}')
        _check(g['base'] == _isnum(w['base']) and g['node'] == node_ok and g['ghost'] == _isnum(w['ghost']) and g['floor'] == has_f and g['edge'] == bool(fa and has_f),
               f'{ctx} lane {w["c"]}: bars base={g["base"]} node={g["node"]} ghost={g["ghost"]} floor={g["floor"]} edge={g["edge"]} want {_isnum(w["base"])} {node_ok} {_isnum(w["ghost"])} {has_f} {fa}')
        if node_ok:
            _check(g['val'].startswith(f'{w["node"]:.3f} ms'), f'{ctx} lane {w["c"]}: value {g["val"]!r} want it to start with {w["node"]:.3f} ms')
        elif _isnum(w['base']):
            _check(g['val'].startswith(f'{w["base"]:.3f} ms'), f'{ctx} lane {w["c"]}: value {g["val"]!r} want it to start with {w["base"]:.3f} ms')
        else:
            _check(g['val'].startswith('—'), f'{ctx} lane {w["c"]}: value {g["val"]!r} want a dash')
        want_pof = 1 if mem and has_f and _isnum(meas) else 0
        pct_ok = (not want_pof) or ('floor above measured' in g['val'] if fa else f'{w["floor"] / meas * 100:.1f} % of floor' in g['val'])
        _check(g['pof'] == (0 if fa else want_pof) and pct_ok, f'{ctx} lane {w["c"]}: percent-of-floor text {g["val"]!r} (memory {mem}, floor above {fa})')
        vals = [v for v in (w['base'], w['node'], w['ghost'], w['floor']) if _isnum(v) and v > 0]
        if vals:
            maxes.append(max(vals))
    want_axis = 'log' if maxes and max(maxes) / min(maxes) > 4 else 'lin'
    _check(h['axis'] == want_axis, f'{ctx}: axis {h["axis"]} want {want_axis} (lane maxima {maxes})')
    _HERO_LAST[name] = (f'class=lanes lanes={len(got)}/{len(rows)} nbar=ok ghost=ok floor=ok glow=ok cdiff=ok sweep=ok roof0=ok moe1=ok '
                        f'pof=ok axis={h["axis"]}')
    # the side column is mounted only when it has a child: none at step 0 (no attempt, no facts), always at an attempt step
    _check(h['pat'] == 1 and h['side'] == (a is not None), f'{ctx}: hatch patterns {h["pat"]}, side column {h["side"]} want {a is not None}')
    if a is None:
        _check(h['cfg'] == [] and h['sw'] == [] and h['asm'] == '', f'{ctx}: side column is not empty at step 0')
        return
    o = a.get('config')
    if isinstance(o, dict) and o:
        b = next((x for x in atts if x['node'] == a.get('base')), None) if _isint(a.get('base')) else None
        q = (b or {}).get('config') if isinstance((b or {}).get('config'), dict) else None
        want = [(key, bool(q is not None and (key not in q or _jd(o[key]) != _jd(q[key])))) for key in o]
        _check([(x['k'], x['chg']) for x in h['cfg']] == want, f'{ctx}: config rows {[(x["k"], x["chg"]) for x in h["cfg"]]} want {want}')
    cells = (a.get('sweep') or {}).get('cells') or []
    top = sorted(cells, key=lambda c: (not _isnum(c.get('optimized_ms')), c.get('optimized_ms') if _isnum(c.get('optimized_ms')) else 0))[:16]
    want_n = len(top) + (1 if len(cells) > 16 else 0)
    want_sp = sum(1 for c in top if _isnum(c.get('spill_bytes')) and c['spill_bytes'] > 0)
    got_sp = sum(1 for x in h['sw'] if x['spill'])
    want_best = sum(1 for c in top if c.get('best') is True)
    _check(len(h['sw']) == want_n and got_sp == want_sp and sum(1 for x in h['sw'] if x['best']) == want_best,
           f'{ctx}: sweep strip {len(h["sw"])} chips, spill {got_sp}; want {want_n} chips, spill {want_sp}')


def _agents_check(name, k, mx, st, tu, atts):
    """The agent strip counts only the work up to step k: outputs of the shown nodes (base 0 plus the attempt nodes of steps 1..k),
    plus node-less outputs earlier than the first output of any unshown node; the last step counts every output."""
    rows = {x['role']: x for x in tu.get('agents') or []}
    shown = {0} | {a['node'] for a in atts[:min(k, len(atts))]}
    cut = min((sp for x in rows.values() for nd, sp in zip(x.get('at_nodes') or [], x.get('at_steps') or [])
               if _isint(nd) and nd not in shown and _isint(sp)), default=float('inf'))
    for g in st['agents']:
        x = rows.get(g['role'])
        if x is None:
            continue
        if k >= mx:
            want = x.get('outputs') or 0
        else:
            want = 0 if g['role'] == 'integration' else sum(
                1 for nd, sp in zip(x.get('at_nodes') or [], x.get('at_steps') or [])
                if _isint(sp) and sp < cut and (not _isint(nd) or nd in shown))
        ctx = f'ko-step {name} k={k} agent {g["role"]}'
        _check(g['n'] == want and g['n'] <= (x.get('outputs') or 0), f'{ctx}: count {g["n"]} want {want} (outputs {x.get("outputs")})')
        absent = x.get('state') == 'not_run' and bool(x.get('reason'))
        if k < mx:
            # before the last step: the Integration box stays dark, and no role counts an output of a step at or after the cut
            early = sum(1 for sp in x.get('at_steps') or [] if _isint(sp) and sp < cut)
            _check(g['role'] != 'integration' or g['n'] == 0, f'{ctx}: Integration box counts {g["n"]} before the last step')
            _check(g['n'] <= early, f'{ctx}: count {g["n"]} exceeds the {early} outputs before step {cut}')
            if k == 0 and any(_isint(nd) for y in rows.values() for nd in y.get('at_nodes') or []) and g['role'] in ('design', 'impl', 'verify'):
                _check(g['n'] == 0, f'{ctx}: count {g["n"]} at step 0 on a run with node outputs, want 0')
            _check(g['cls'] == ('not_run' if absent or want == 0 else 'done'), f'{ctx}: class {g["cls"]} with count {want}')


def _int_step_check(name, st, tu, atts, B, has_agents):
    """The Integration step: halo on the best node, `best #n` label, caption from the output card, KPI cards of the best attempt."""
    oc = tu.get('output_card') or {}
    ctx = f'ko-step {name} Integration k={st["k"]}'
    _check(st['halo'] == str(B), f'{ctx}: halo {st["halo"]} want {B}')
    if has_agents and any(x.get('role') == 'integration' for x in tu.get('agents') or []):
        _check(st['agon'] == ['integration'], f'{ctx}: glowing agents {st["agon"]} want [integration]')
        _check(st['pill'] == 1 and st['ptext'].startswith(f'best #{B}'), f'{ctx}: pill {st["pill"]} {st["ptext"]!r} want best #{B}')
    _check(st['tu'] == f'best #{B}', f'{ctx}: time unit {st["tu"]!r} want best #{B}')
    _check(st['cap'].startswith('Integration'), f'{ctx}: caption {st["cap"]!r} does not start with Integration')
    want_cap = f'best #{B} ' if B > 0 else 'baseline '
    _check(want_cap in st['cap'], f'{ctx}: caption {st["cap"]!r} lacks {want_cap!r}')
    if has_agents and not any(x.get('role') == 'integration' for x in tu.get('agents') or []):
        _check(st['agon'] == [] and st['pill'] == 0, f'{ctx}: no integration agent but glowing {st["agon"]} pills {st["pill"]}')
    if oc.get('present') and oc.get('status'):
        _check(f'status {oc["status"]}' in st['cap'], f'{ctx}: caption {st["cap"]!r} lacks status {oc["status"]}')
    ba = next((x for x in atts if x.get('node') == B), None)
    if ba is not None:
        for key, field in (('tb', 'optimized_ms'), ('sb', 'speedup'), ('rb', 'roofline_pct')):
            want_num = _isnum(ba.get(field))
            _check((st[key].strip() != '\u2014') == want_num, f'{ctx}: {key} {st[key]!r} but best attempt {field}={ba.get(field)!r}')
            if want_num:
                t = st[key].strip()
                if key == 'tb':
                    got, tol = float(t.split()[0]), 0.0005
                elif key == 'sb':
                    _check(t.endswith('x'), f'{ctx}: sb {t!r} does not end with x')
                    got, tol = float(t[:-1]), 0.005
                else:
                    got, tol = float(t.split('%')[0].strip()), 0.05
                _check(abs(got - ba[field]) <= tol, f'{ctx}: {key} {t!r} is not the best node #{B} {field}={ba[field]!r}')
    elif B == 0 and _isnum(tu.get('baseline_ms')):
        _check(st['tb'].strip() != '—' and abs(float(st['tb'].split()[0]) - tu['baseline_ms']) <= 0.0005,
               f'{ctx}: tb {st["tb"]!r} want baseline {tu["baseline_ms"]!r} ms')


def _frames(name, static, out_root, rid, steps):
    """One shot per step of `steps` (at most 12 entries, a bounded loop): `frame.html` is the rendered page plus FRAME_JS."""
    page = static.read_text(encoding='utf-8')
    head, sep, tail = page.rpartition('</body>')
    _check(sep, f'{name}: rendered page has no </body>')
    frame = static.parent / 'frame.html'
    frame.write_text(head + FRAME_JS + sep + tail, encoding='utf-8')
    last = steps[-1]
    for k in steps:
        _shot(f'ko-frame-{name}-k{k:02d}', f'{frame.resolve().as_uri()}?kor={rid}&kok={k}', out_root, 960)
        print(f'KO-FRAME {name} k={k}/{last}', flush=True)


def _step_frames(name, snap, static, out_root):
    """Every step 0..len(attempts) (+1 with an Integration step) of the workflow dashboard of `name`; returns the number of frames shot."""
    tu = _tuning(snap)
    steps = list(range(len(tu.get('attempts') or []) + int(_has_int(tu)) + 1))
    _frames(name, static, out_root, tu.get('run_id'), steps)
    return len(steps)


def _wf_state(name, snap):
    keep = _node(snap, 'perfwf_keep') or {}
    cur = (snap['perf'].get('workflow') or {}).get('current') or 'none'
    print(f'WFSTATE {name} current={cur} keep={keep.get("state") or "none"} note={keep.get("note") or "none"}', flush=True)


def test_wfshots_e2e(tmp_path):
    print('')
    _gate()
    out_root = Path(os.environ.get('PERF_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    work = tmp_path / 'work'
    done = 0
    frames = 0
    _INT_NAMES.clear()
    work_static = lambda n: work / n / 'static' / 'index.html'  # noqa: E731

    _, multi = _collect_full(work, 'wf-multi-round')
    r = _wf_shot('wf-multi-round', multi, work, out_root)
    _check(r['wf_lane'] == 8 and 'perfwf_write' in r['running'], f'wf-multi-round: wf_lane={r["wf_lane"]} running={r["running"]}')
    _check(r['krows'] >= 6, f'wf-multi-round: krows={r["krows"]}, want >= 6')
    done += 1

    _, ng = _collect_full(work, 'wf-stop-no-gain')
    r = _wf_shot('wf-stop-no-gain', ng, work, out_root)
    _check('plateau' in (_node(ng, 'perf_exit') or {}).get('note', ''), 'wf-stop-no-gain: perf_exit note lacks plateau')
    _check((_node(ng, 'perfwf_engine') or {}).get('state') == 'skipped', 'wf-stop-no-gain: perfwf_engine not skipped')
    _check('Summary' in r['wftext'], f'wf-stop-no-gain: wftext {r["wftext"]!r} does not name Summary')
    done += 1

    _, goal = _collect_full(work, 'wf-stop-goal')
    r = _wf_shot('wf-stop-goal', goal, work, out_root)
    _check('exhausted' in (_node(goal, 'perf_exit') or {}).get('note', ''), 'wf-stop-goal: perf_exit note lacks exhausted')
    _check((_node(goal, 'perfwf_engine') or {}).get('state') == 'done', 'wf-stop-goal: perfwf_engine not done')
    _check(r['kwhy'] >= 1, f'wf-stop-goal: kwhy={r["kwhy"]}, want >= 1 (round reason)')
    done += 1

    _, ab = _collect_full(work, 'wf-absent')
    r = _wf_shot('wf-absent', ab, work, out_root)
    _check(r['wf_lane'] == 8, f'wf-absent: wf_lane={r["wf_lane"]}, want 8')
    _check(r['wftext'].startswith('KO run: absent - no kernel_optimizer_launch_args.json'), f'wf-absent: wftext {r["wftext"]!r}')
    _check(r['ktext'].startswith('Kernels tuned: absent -') and r['krows'] == 0, f'wf-absent: ktext {r["ktext"]!r} krows={r["krows"]}')
    done += 1

    _, rem = _collect_full(work, 'wf-remote')
    r = _wf_shot('wf-remote', rem, work, out_root)
    _check('box1' in r['wftext'] and 'ko_exec.sh get' in r['wftext'], f'wf-remote: wftext {r["wftext"]!r}')
    done += 1

    _, br = _collect_full(work, 'wf-before-round')
    r = _wf_shot('wf-before-round', br, work, out_root)
    _wf_state('wf-before-round', br)
    _check(r['wf_lane'] == 8, f'wf-before-round: wf_lane={r["wf_lane"]}, want 8')  # all eight stages before a run (b630b258a; wf-absent above)
    _check(len(br['perf']['rounds']) == 0, f'wf-before-round: rounds={len(br["perf"]["rounds"])}, want 0')
    _check(r['wftext'].startswith('KO run: absent - no kernel_optimizer_launch_args.json'), f'wf-before-round: wftext {r["wftext"]!r}')
    _check(r['krows'] == 0, f'wf-before-round: krows={r["krows"]}, want 0')
    done += 1

    for name, step in (('wf-attempt-propose', 'perfwf_propose'), ('wf-attempt-test', 'perfwf_test')):
        _, sn = _collect_full(work, name)
        r = _wf_shot(name, sn, work, out_root)
        _wf_state(name, sn)
        _check(r['wf_lane'] == 8 and step in r['running'], f'{name}: wf_lane={r["wf_lane"]} running={r["running"]}')
        done += 1

    for name, last in (('wf-attempt-kept', 'kept'), ('wf-attempt-dropped', 'dropped')):
        _, sn = _collect_full(work, name)
        r = _wf_shot(name, sn, work, out_root)
        _wf_state(name, sn)
        keep = _node(sn, 'perfwf_keep') or {}
        _check(r['wf_lane'] == 8 and not [i for i in r['running'] if i.startswith('perfwf_')],
               f'{name}: wf_lane={r["wf_lane"]} running={r["running"]}')
        _check(sn['perf']['workflow'].get('current') == 'keep', f'{name}: current={sn["perf"]["workflow"].get("current")!r}')
        _check(keep.get('state') == 'done' and f'last: {last}' in keep.get('note', ''), f'{name}: keep node {keep!r}')
        if last == 'dropped':
            _check(keep.get('fails') == 1, f'{name}: keep fails={keep.get("fails")!r}, want 1')
        done += 1

    _, tr = _collect_full(work, 'wf-tree')
    r = _wf_shot('wf-tree', tr, work, out_root, js=SWEEP_JS)
    for want in ('Attempt tree (by base node)', 'Kernel roofline', 'revisit (best then #3)', 'graft from #2',
                 'rejected: slower', 'rejected: noise_bound', 'rejected: correctness', 'rejected: support',
                 'guided by: load chain bound', 'no roofline_pct in the verify section', 'new best',
                 'best is still #'):
        _check(want in r['wftext'], f'wf-tree: wftext lacks {want!r}')
    tree_txt = r['wftext'][r['wftext'].index('Attempt tree'):r['wftext'].index('Attempts (newest first)')]
    _check('penalty' not in tree_txt, 'wf-tree: tree text names penalty')
    d = _dash('wf-tree', tr, r)
    _check(d['arcs'] >= 2, f'wf-tree: arcs={d["arcs"]}, want >= 2 (revisit and graft)')
    frames += _step_frames('wf-tree', tr, work_static('wf-tree'), out_root)
    done += 1

    for name, wants in (
            ('wf-kv-compute', ('Kernel panel: compute + moe', 'XMX active', 'the run writes no achieved TFLOP/s')),
            ('wf-kv-fused', ('Kernel panel: memory + fused', 'gap', 'kernels/call 9 -> 3',
                             'hw_profile_status unavailable')),
            ('wf-kv-moe-mem', ('Kernel panel: memory + moe', 'kernel floor',
                               'is above the measured baseline', 'roofline note:', 'no per-expert load'))):
        _, sn = _collect_full(work, name)
        r = _wf_shot(name, sn, work, out_root)
        for want in wants:
            _check(want in r['wftext'], f'{name}: wftext lacks {want!r}')
        panel = r['wftext'][r['wftext'].index('Kernel panel'):r['wftext'].index('Attempt tree')]
        _check('penalty' not in panel, f'{name}: kernel panel text names penalty')
        done += 1

    R4_ALL = ('Agents:', 'Best so far:', 'Measurement:', 'Input contract:')
    for name, wants in (
            ('wf-r4-compute', ('Sweep:', 'impl tries', ' (hot)')),
            ('wf-r4-memory', ('hw_profile_status unavailable', 'no memory/timing_convention.json',
                              'no integration_agent output')),
            ('wf-r4-fused', ('4 K', '2 K', 'integration output has no status')),
            ('wf-r4-moe', ('expert load', 'contract_meta.json', 'impl tries 3 / 10'))):
        _, sn = _collect_full(work, name)
        r = _wf_shot(name, sn, work, out_root, js=SWEEP_JS)
        for want in R4_ALL + wants:
            _check(want in r['wftext'], f'{name}: wftext lacks {want!r}')
        # the output contract card exists only at the last step; SWEEP_JS leaves wf-r4-compute on its sweep step
        at_last = name != 'wf-r4-compute'
        _check(('Output contract:' in r['wftext']) == at_last,
               f'{name}: Output contract text present={"Output contract:" in r["wftext"]}, want {at_last} (shown step is last: {at_last})')
        _check(r['kosvg'] > 0, f'{name}: no g.ko-sn node in the SVG tree')
        _check(r['koring'] is True, f'{name}: no .ko-ring gauge')
        _svg_root(r)
        if name == 'wf-r4-compute':
            _check(r['kosweep'] >= 3, f'{name}: kosweep={r["kosweep"]}, want >= 3')
            # the sweep renders once (the drawer of its node): its grid outlines exactly one cell
            g = r['kosweepbestgroups']
            _check(g and all(n == 1 for n in g), f'{name}: kosweepbest per sweep grid={g}, want 1 each')
            d = _dash(name, sn, r)
            _check('plateau 3 tries, no gain' in d['plat'], f'{name}: plateau labels {d["plat"]}')
            _check(len(d['sweep']) == 1, f'{name}: {len(d["sweep"])} sweep grids, want 1')
            sw = d['sweep'][0]
            _check(sw['cells'] and all(re.match(r'^XPF=\d+$', c) for c in sw['cells']), f'{name}: sweep cell labels {sw["cells"]}')
            _check('WG_M=256' in sw['const'] and 'TM=32' in sw['const'], f'{name}: sweep const {sw["const"]!r}')
            print(f'KO-SWEEP {name} vary=XPF const=ok', flush=True)
            # the scrubber sits on the sweep step here; the output contract rows show only at the last step
            last = [s for x in r['kostep'] for s in x['steps'] if s['k'] == x['max']]
            _check(any('status integrated' in s.get('octext', '') for s in last),
                   f'{name}: output contract at the last step lacks status integrated: {[s.get("octext") for s in last]}')
        else:
            _dash(name, sn, r)
        frames += _step_frames(name, sn, work_static(name), out_root)
        r4 = r['wftext'][r['wftext'].index('Agents:'):]
        _check('penalty' not in r4, f'{name}: new sections name penalty')
        done += 1

    _wf_shot('wf-maxnote', _maxnote(multi), work, out_root)
    done += 1

    # every tuned run carries its own tree, kernel roofline and kernel panel data (the page block is collapsed)
    runs = multi['perf']['kernels']['runs']
    _check(runs and all('kernel_view' in x and 'kernel_roofline' in x and 'best_path' in x for x in runs),
           'wf-multi-round: kernels.runs[*] lack kernel_view / kernel_roofline / best_path')

    _check(_CFG_MODES['diff'] >= 1, f'no config diff step over the fixture dashboards {_CFG_MODES}')
    print(f'KO-CFG diff={_CFG_MODES["diff"]} same={_CFG_MODES["same"]} full={_CFG_MODES["full"]}', flush=True)
    _check(done == 19, f'{done} shots done')
    print(f'WFSHOTS-DONE {done}', flush=True)
    _check(frames == 20 + len(_INT_NAMES), f'{frames} step frames, want {20 + len(_INT_NAMES)} (8 + 5 + 2 + 3 + 2, plus one per Integration step {_INT_NAMES})')
    print(f'WFFRAMES-DONE {frames}', flush=True)


def _svg_root(r):
    """Every `.ko-svgtree` root is styled like a node and its full `#0 baseline` label sits inside the svg and the rect."""
    for e in r['kosvgroot']:
        _check(e['fill'] not in ('rgb(0, 0, 0)', 'black'), f"ko-svg-root: fill {e['fill']}")
        _check(e['text'].startswith('#0 baseline'), f"ko-svg-root: text {e['text']}")
        _check(e['inside'] is True, f"ko-svg-root: inside {e['inside']}")


def test_ko_real_run_shot(tmp_path):
    """Opt-in: a real KO run under the task dir named by env `KO_REAL_RUN_TASK` shows tree, gauge and kernel panel."""
    task = os.environ.get('KO_REAL_RUN_TASK')
    if not task:
        print('SKIP: KO_REAL_RUN_TASK not set', flush=True)
        return
    _gate()
    base = tmp_path / 'real'
    out = base / 'out'
    out.mkdir(parents=True)
    llm_backend._PREV.clear()
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                            '--task-dir', task, '--home', str(base / 'home'),
                                            '--laiath', str(HERE.parents[3]),
                                            '--projects-dir', str(_mkdir(base / 'projects'))]))
    state.collect_once()
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    _check(snap['perf']['present'] is True, 'ko-real: perf.present is not true')
    wfs = snap['perf'].get('workflow') or {}
    kns = snap['perf'].get('kernels') or {}
    views = ([wfs] if wfs.get('present') is True else []) + list(kns.get('runs') or [])
    seen = 0
    printed = []
    for v in views:
        cls = (v.get('kernel_view') or {}).get('classes')
        if cls:
            seen += 1
            printed.append(v.get('run_id'))
            print(f"KO-REAL-VIEW {v.get('run_id')} classes={'+'.join(cls)}", flush=True)
    _check(seen, f"ko-real: no run with kernel_view.classes (workflow: {wfs.get('reason')!r}; "
                 f"kernels: {kns.get('reason')!r})")
    open_all = "document.querySelectorAll('details.ko-run').forEach(function(d){d.open=true;});" + SWEEP_JS
    r = perf_layout.check(snap, base / 'probe', 'ko-real', js=open_all)
    txt = r['wftext'] + ' ' + r['krunstext']
    for want in ('Kernel panel:', 'kernel floor', 'Agents:', 'Best so far:', 'Measurement:'):
        _check(want in txt, f'ko-real: page text lacks {want!r}')
    _svg_root(r)
    shown = _views_ok('ko-real', snap, r)
    for rid in printed:
        _check(rid in shown, f'ko-real: run {rid} has no page block')
    for t in r['koviews']:
        head = next((ln.strip() for ln in re.findall(r'Kernel panel: .{0,60}', t)), 'none')
        rid = next((str(v.get('run_id')) for v in views if str(v.get('run_id')) in t), 'none')
        print(f'KO-REAL-PANEL {rid} {head}', flush=True)
    dash_runs = []
    # per-run views from data; each run is checked against its own page block (run block or Now Panel)
    for v in views:
        if not (v.get('kernel_view') or {}).get('classes'):
            continue
        rid = v.get('run_id')
        _check(any(a.get('state') == 'done' for a in (v.get('agents') or [])), f'ko-real: run {rid} has no done agent')
        _check(v.get('best_curve'), f'ko-real: run {rid} has an empty best_curve')
        _check(set(v.get('trust') or {}) >= {'clock', 'timing', 'best_perf', 'cache', 'noise'},
               f'ko-real: run {rid} trust lacks one of the five items')
        # the page block of this run: its `details.ko-run` (summary names the run id), else the Now Panel full view
        # (a run shown in the Now Panel has no `details.ko-run`, so block order is not kernels.runs order)
        i = next((j for j, t in enumerate(r['korunsums']) if f' · {rid}:' in t), None)
        if i is not None:
            nsvg, nsw = r['kosvgruns'][i], r['kosweepruns'][i]
        else:
            _check(r['wffull'] and str(rid) in r['wftext'], f'ko-real: run {rid} is in neither a run block nor the Now Panel')
            nsvg, nsw = r['kosvg'], r['kosweep']
        has_sweep = any(a.get('sweep') for a in (v.get('attempts') or []))
        _check(nsvg > 0, f'ko-real: run {rid} has no g.ko-sn node on the page')
        _check(not has_sweep or nsw > 0, f'ko-real: run {rid} has a sweep attempt but no ko-sw cell on the page')
        bsuffix = '-'
        if has_sweep:
            nbest = sum(1 for a in (v.get('attempts') or []) for c in ((a.get('sweep') or {}).get('cells') or [])
                        if c.get('best') is True)
            pbest = r['kosweepbestruns'][i] if i is not None else r['kosweepbest']
            _check(nbest >= 1 and pbest >= 1, f'ko-real: run {rid} best cells data={nbest} page={pbest}')
            bsuffix = f'{nbest}/{pbest}'
        print(f"KO-REAL-R4 {rid} agents=ok curve=ok trust=ok tree=ok sweep={'ok' if has_sweep else 'none'} "
              f"best={bsuffix}", flush=True)
        # the run's dashboard: two columns, its slider walks every attempt, no reason sentence in a card, and the
        # sweep grids hold only varying keys (no key of a cell label is in the const line) with a best cell
        dash = next((x for x in r['kodash'] if x['run'] == str(rid)), None)
        _check(dash is not None, f'ko-real: run {rid} has no .ko-dash (dashes {[x["run"] for x in r["kodash"]]})')
        natt = len(v.get('attempts') or [])
        _check(dash['cols'] == 2 and dash['nodes_max'] == natt and dash['max'] == natt + _has_int(v) and dash['nodes_0'] == 0 and dash['cardbad'] == 0,
               f'ko-real: run {rid} dash cols={dash["cols"]} nodes_max={dash["nodes_max"]} max={dash["max"]} '
               f'attempts={natt} nodes_0={dash["nodes_0"]} cardbad={dash["cardbad"]}')
        for g in dash['sweep']:
            ckeys = {t.split('=')[0] for t in g['const'].split()}
            lkeys = {t.split('=')[0] for c in g['cells'] for t in c.split()}
            _check(not (ckeys & lkeys), f'ko-real: run {rid} sweep keys {sorted(ckeys & lkeys)} in both const and cell labels')
        ncell = sum(len(g['cells']) for g in dash['sweep'])
        _check(not has_sweep or ncell >= 1, f'ko-real: run {rid} sweep grid has no cell')
        print(f"KO-REAL-DASH {rid} cols=2 scrub=ok cardbad=0 sweepvary={'ok' if has_sweep else 'none'}", flush=True)
        _step_check(str(rid), 'KO-REAL-STEP', v, r, rid, real_task=task, wf_cb=v.get('case_base') or [])
        _layout_check('KO-REAL-LAYOUT', str(rid), v, r, rid)
        bn = sorted(a.get('node') for a in (v.get('attempts') or []))
        dash_runs.append((rid, dash['max'], bn.index(v.get('best_node')) + 1 if v.get('best_node') in bn else 0))
    use = base / 'snap.json'
    use.write_text(json.dumps(snap), encoding='utf-8')
    static = base / 'static' / 'index.html'
    _render(use, static)
    out_root = Path(os.environ.get('PERF_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    _shot('ko-real', static.resolve().as_uri(), out_root, max(r['sperf_bottom'], r['flow_bottom']))
    for rid, mx, best in dash_runs:
        # all steps when the slider has at most 11, else 12 steps: the first, the best, the last and evenly spaced ones
        steps = list(range(mx + 1)) if mx <= 11 else sorted(({round(i * mx / 11) for i in range(9)} | {0, best, mx}))[:12]
        _frames(re.sub(r'[^A-Za-z0-9_.-]', '_', str(rid)), static, out_root, rid, steps)
        print(f'KO-REAL-FRAMES {rid} {len(steps)}', flush=True)
    print('REALSHOT-DONE', flush=True)


def _ko_launch(path, run_id, kname, wf):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {'kernel': {'name': kname, 'combination': ['ffi_' + kname]}} if kname else {}
    path.write_text(json.dumps({'args': {'run_id': run_id, 'workflow_dir': str(wf), 'input_contract': {'meta': meta}}}),
                    encoding='utf-8')


def test_ko_kernels_name_from_other_launch_args(tmp_path):
    """An older run's kernel name comes from another `.laiath/tmp/**/kernel_optimizer_launch_args.json` with its run_id."""
    import perf_view
    root = tmp_path / 'repo'
    td = root / '.laiath' / 'tasks' / 'tsk'
    td.mkdir(parents=True)
    wf = root / 'wf'
    runs = wf / '.runs'
    for rid in ('r_new', 'r_old', 'r_nested', 'r_none'):
        (runs / rid / 'memory').mkdir(parents=True)
        (runs / rid / 'memory' / 'node_0.json').write_text('{"node_id": 0}', encoding='utf-8')
    tmp = root / '.laiath' / 'tmp'
    _ko_launch(tmp / 'tsk' / 'kernel_optimizer_launch_args.json', 'r_new', 'k_new', wf)
    _ko_launch(tmp / 'ko-old' / 'kernel_optimizer_launch_args.json', 'r_old', 'k_old', wf)
    _ko_launch(tmp / 'tsk' / 'ko-nested' / 'kernel_optimizer_launch_args.json', 'r_nested', 'k_nested', wf)
    _ko_launch(tmp / 'ko-empty' / 'kernel_optimizer_launch_args.json', 'r_none', None, wf)
    _, k = perf_view._ko_runs(td, [], [])
    got = {r['run_id']: (r['kernel'], r['kernel_reason']) for r in k['runs']}
    print(f'KO-KNAME {sorted(got.items())}', flush=True)
    assert got['r_new'] == ('k_new', None)
    assert got['r_old'] == ('k_old', None)
    assert got['r_nested'] == ('k_nested', None)
    assert got['r_none'][0] is None and 'launch args' in got['r_none'][1]


def test_epic_bound_perf_reads_child_dir(tmp_path):
    """Bound to the epic itself, the perf section reads the perf child (a sibling dir), so its tuning runs show."""
    import perf_view
    root = tmp_path / 'repo'
    tasks = root / '.laiath' / 'tasks'
    epic, child = tasks / 'ep', tasks / 'ep-s1-perf'
    child.mkdir(parents=True)
    epic.mkdir(parents=True)
    (epic / 'handoff.json').write_text(json.dumps({'stages': [
        {'session': 'perf', 'task': 'ep-s1-perf', 'status': 'pending', 'perf': {}}]}), encoding='utf-8')
    wf = root / 'wf'
    (wf / '.runs' / 'r1' / 'memory').mkdir(parents=True)
    (wf / '.runs' / 'r1' / 'memory' / 'node_0.json').write_text('{"node_id": 0}', encoding='utf-8')
    _ko_launch(root / '.laiath' / 'tmp' / 'ep-s1-perf' / 'kernel_optimizer_launch_args.json', 'r1', 'k1', wf)
    sec = perf_view.build(epic, epic)
    got = [(r['run_id'], r['kernel']) for r in sec['kernels']['runs']]
    print(f'EPIC-PERF task={sec["task"]} kernels={got}', flush=True)
    assert sec['task'] == 'ep-s1-perf' and got == [('r1', 'k1')]


def test_ko_share_from_kernel_span_table():
    """A `Kernel / span` + `% of token` hotspot table gives the share by the cell's first `code` span, exact or as a
    prefix of the combination FFI name; the `kernel` + `share` table shape is unchanged."""
    import perf_view
    rows = [['Rank', 'Kernel / span', 'Time per token', '% of token'],
            ['1', '`laiath_esimd_dequant_matvec_q8_0` layer shapes (3072x2304 x96 at 82 us = 92 GB/s, 86%)', '16 ms', '28%'],
            ['2', '`laiath_esimd_moe_fp4_matvec_byid` (gate-up 2304x2304 n_pairs=8, 84%)', '17 ms', '29.0%'],
            ['3', '`laiath_matvec_f32` (2304x64 x192 at 16.5 us)', '5 ms', '9%']]
    shares = perf_view._share_map([rows])
    q8 = perf_view._share_lookup(shares, 'q8_0_matvec_decode_m1_soa', ['laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd'])
    moe = perf_view._share_lookup(shares, 'moe_fp4_matvec_byid_decode', ['laiath_esimd_moe_fp4_matvec_byid'])
    none = perf_view._share_lookup(shares, 'other', ['laiath_esimd_other'])
    old = perf_view._share_lookup(perf_view._share_map([[['kernel', 'share %'], ['k1 (note)', '12.5']]]), 'k1', [])
    print(f'KO-SHARE q8={q8} moe={moe} none={none} old={old}', flush=True)
    assert (q8, moe, none, old) == (28.0, 29.0, None, 12.5)


def test_wfshots_control(tmp_path):
    print('')
    _gate()
    work = tmp_path / 'work'
    path, _ = _collect_full(work, 'wf-multi-round')
    r = perf_layout.check(path, work / 'svg-wf' / 'probe', 'svg-wf', css='g[data-id^=perfwf_] text{font-size:40px !important}')
    _check(r['shown'] == 1, 'control svg-wf: #s-perf not shown')
    print(f'WFSHOT-CONTROL svg-wf svg_overlap={min(r["svg_overlap"], 1)}', flush=True)
    _check(r['svg_overlap'] >= 1, 'control svg-wf: svg_overlap not reported')
