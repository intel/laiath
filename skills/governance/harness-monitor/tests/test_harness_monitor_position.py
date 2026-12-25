# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""t85: flow shows where the run is -- review attribution after implement WPs, edges through skipped stages, and a
current-position cue that survives when nothing is running."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_page as tp  # noqa: E402

TASKRUN = hs.TASKRUN


def _src_dirs():
    return [hs.SERVER.parent.resolve(), (hs.SERVER.parents[2] / 'harness-run-analysis' / 'scripts').resolve(),
            (HERE.parents[3] / '.laiath' / 'scripts').resolve()]


_PARENT = {}  # module __file__ -> resolved parent: Path.resolve per module per call cost more than the snapshot


def _pop_src_modules(dirs):
    popped = {}
    for name, m in list(sys.modules.items()):
        f = getattr(m, '__file__', None)
        if f and f not in _PARENT:
            _PARENT[f] = Path(f).resolve().parent
        if f and _PARENT[f] in dirs:
            popped[name] = sys.modules.pop(name)
    return popped


def _snap(sim, tmp_path):
    """Snapshot in-process through server.main(['--once', ...]) on a fresh import of the source modules (as in a new
    process); the test process's modules, sys.path and priority are left as they were."""
    sim.flush()
    out = tmp_path / 'out'
    dirs = _src_dirs()
    saved_path = sys.path[:]
    saved = _pop_src_modules(dirs)
    try:
        sys.path.insert(0, str(hs.SERVER.parent))
        import server
        server.lower_priority = lambda: None
        assert server.main(['--once', '--out', str(out), *sim.args()]) == 0
    finally:
        _pop_src_modules(dirs)
        sys.modules.update(saved)
        sys.path[:] = saved_path
    return out / 'snapshot.json', json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))


def _parts(snap):
    f = snap['flow']
    return {n['id']: n for n in f['nodes']}, {(e['from'], e['to']): e for e in f['edges']}


def _review(sim, sha):
    sim.agent('check', f'CHECK-MODE: review {sha}', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'clear')],
              handback=hs.CHECK_CLEAR)


def _priority():
    if sys.platform == 'win32':
        import ctypes
        return ctypes.windll.kernel32.GetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess())
    return os.nice(0)


def test_snap_in_process_isolated(tmp_path, monkeypatch):
    """_snap runs server.main in this process: modules, sys.path and priority are as before, and a repeat gives the same flow."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    sim.agent('plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sys.path.insert(0, str(hs.SERVER.parent))
    try:
        import collect
        import server
    finally:
        sys.path.remove(str(hs.SERVER.parent))

    def boom(*_a, **_k):
        raise AssertionError('_snap reused the already-imported collect module')

    monkeypatch.setattr(collect, 'build_snapshot', boom)  # cached modules are poisoned: only a fresh import can snapshot
    before = (sys.modules.get('collect'), sys.modules.get('server'), sys.path[:], _priority())
    assert before[0] is collect and before[1] is server
    _p, a = _snap(sim, tmp_path / 'a')
    sim.flush = lambda: None  # same tree for both: a second flush would append another user 'end' message
    _p, b = _snap(sim, tmp_path / 'b')
    assert (sys.modules.get('collect'), sys.modules.get('server'), sys.path[:], _priority()) == before
    assert sys.modules['collect'] is collect and sys.modules['collect'].build_snapshot is boom

    def proj(snap):
        n, e = _parts(snap)
        return sorted((k, v['state'], v['runs']) for k, v in n.items()), sorted((k, v['count']) for k, v in e.items())
    assert proj(a) == proj(b)


def test_review_after_implement_is_code_review_not_debug_gate(tmp_path):
    """A debug early in the run must not pull every later implement-WP review/commit into the debug loop."""
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    sim.agent('plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], handback='plan done')
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='cargo test'))],
              handback=hs.FIXED('C04'))
    sim.main_bash(f'{hs.TASKRUN} C04')  # D35: a commit is Promote + commit only after a fix-verify run
    _review(sim, 'abc200')  # the debug fix's code gate (new order: before the commit, was after it)
    sim.main_bash('git commit -m fix')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP2.md', [('Edit', dict(file_path='b.rs'))],
              handback='WP2 done')
    sim.main_bash('git commit -m wp2')
    _review(sim, 'abc300')  # review of an implement WP
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              handback='FIX1 done')
    sim.main_bash(f'{hs.TASKRUN} C04')  # FIX1 fix proof, then the CLAUDE.md fix loop to the commit
    _review(sim, 'abc400')  # code gate on the uncommitted FIX1 fix (new order: before the sweep and commit)
    sim.main_bash(f'{hs.TASKRUN} --stale --target C04')
    sim.main_bash(f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C04 && git commit -m fix1')
    _p, snap = _snap(sim, tmp_path)
    nodes, ed = _parts(snap)
    # new order: both fix commits are preceded by their code gate (abc200, abc400): gate 1 -> 2, code_review 2 -> 1 (abc300)
    assert nodes['dbg_code_gate']['runs'] == 2
    assert nodes['code_review']['runs'] == 1
    assert nodes['dbg_promote_commit']['runs'] == 2  # the debug fix commit + the FIX1 commit, never the WP2 commit
    assert ed[('implement', 'code_review')]['count'] == 1
    assert ed[('fix_implement', 'dbg_fix_verify')]['count'] == 1
    # old: promote->code_review == 1 (review after the commit); new: that edge is a C-RET return edge credited to the loop's
    # origin, and only the first loop is followed by an act (the WP2 implement), so promote->implement == 1, ->code_review == 0
    assert ed[('dbg_promote_commit', 'implement')]['count'] == 1
    assert ed[('dbg_promote_commit', 'code_review')]['count'] == 0
    assert ('fix_implement', 'code_review') not in ed
    # old: promote->dbg_code_gate == 1; new order has no such edge, the gate is entered from fix-verify (one per loop)
    assert ('dbg_promote_commit', 'dbg_code_gate') not in ed
    assert ed[('dbg_fix_verify', 'dbg_code_gate')]['count'] == 2


def test_bypass_edge_around_skipped_stage(tmp_path):
    """plan -> implement with no plan_review run (EXEMPT task): one synthetic `bypass` edge joins the two visited stages;
    the edges into/out of the skipped stage stay idle and fail edges are never invented."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    sim.agent('plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], handback='plan done')
    hs._impl_phase(sim, 2)
    _review(sim, 'abc123')
    sim.agent('debug', 'debug a user report\nObserved: x', [('Bash', dict(command='cargo test'))],
              handback=hs.FIXED('C04'))
    sim.main_bash(f'{hs.TASKRUN} C04')
    _p, snap = _snap(sim, tmp_path)
    nodes, ed = _parts(snap)
    assert nodes['plan_review']['runs'] == 0
    assert ed[('plan', 'plan_review')]['state'] == 'idle' and ed[('plan_review', 'implement')]['state'] == 'idle'
    bp = ed[('plan', 'implement')]
    assert bp['kind'] == 'bypass' and bp['skipped'] == ['plan_review'] and bp['state'] == 'traversed' and bp['count'] == 2
    # D30: a bypass runs over `next` edges only; the debug after Code review (no smoke run, FIXED report) enters from Main.
    # No Build+ULT stage ran (optional main node, plan.md re-plan 4 §R1): Implement -> Code review is the bypass over it.
    assert [(k, e['skipped']) for k, e in ed.items() if e['kind'] == 'bypass'] == [
        (('plan', 'implement'), ['plan_review']), (('implement', 'code_review'), ['build_ult']),
        (('dbg_debug', 'dbg_fix_verify'), ['dbg_build_ult'])]  # R8: the debug's proof run skipped the loop Build+ULT stage
    assert ('code_review', 'dbg_debug') not in ed
    assert ed[('main_agent', 'dbg_debug')]['kind'] == 'entry' and ed[('main_agent', 'dbg_debug')]['count'] == 1
    assert ed[('implement', 'code_review')]['state'] == 'traversed'
    assert ed[('code_review', 'smoke')]['state'] == 'idle'  # smoke never ran: the fail edge into debug stays dark
    assert ed[('smoke', 'dbg_debug')]['state'] == 'idle'


def test_current_position_when_idle(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 2)
    _review(sim, 'abc123')
    sim.finish_meta(stop_reason='completed')
    _p, snap = _snap(sim, tmp_path)
    nodes, ed = _parts(snap)
    assert not any(e['state'] == 'active' for e in ed.values() if e['kind'] != 'talk')
    assert [k for k, n in nodes.items() if n['current']] == ['code_review']
    assert [k for k, e in ed.items() if e['current']] == [('implement', 'code_review')]


def test_current_position_prefers_running(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    _review(sim, 'abc100')
    hs._impl_phase(sim, 1, running_last=True)
    sim.t -= 200.0
    _review(sim, 'abc123')  # started after the running implement, but it has finished
    _p, snap = _snap(sim, tmp_path)
    nodes, ed = _parts(snap)
    assert nodes['implement']['state'] == 'running'
    assert [k for k, n in nodes.items() if n['current']] == ['implement']
    assert ed[('plan_review', 'implement')]['state'] == 'active' and ed[('plan_review', 'implement')]['current']


def test_fix_verify_runner_mentioning_probe_is_not_plan_review(tmp_path):
    """A debug FIX-VERIFY runner whose prompt also names `validation_status.py probe` stays in the fix loop."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.runner(f'{hs.TASKRUN} C04', prompt='FIX-VERIFY: C04\nif it refuses, run validation_status.py probe first',
               handback='C04 PASS')
    _p, snap = _snap(sim, tmp_path)
    nodes, _ed = _parts(snap)
    assert nodes['plan_review']['runs'] <= 1
    assert not nodes['plan_review']['current']


_TAIL = r"""
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const svg=ids.flowwrap.children[0],cur=[],tags=[],ecur=[];
walk(svg,n=>{const c=n.attrs['class']||'';if(n.tag==='g'&&n.children.some(r=>r.tag==='rect'&&r.attrs['class']==='cur'))cur.push(c);
 if(/curtag/.test(c))tags.push(n.textContent);if((n.tag==='line'||n.tag==='path')&&/e-cur/.test(c)&&!/entry/.test(c))ecur.push(n.attrs['marker-end']);});
console.log(JSON.stringify({cur,tags,ecur,legend:ids.flowwrap.textContent}));
"""


def test_page_marks_last_step(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 2)
    _review(sim, 'abc123')
    sim.finish_meta(stop_reason='completed')
    sp, _snapd = _snap(sim, tmp_path)
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    stub = tp._STUB[:tp._STUB.index('function walk')] + _TAIL
    r = subprocess.run([node, '-e', stub, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d['cur'] == ['n-done']  # g keeps class n-<state> (DOM probes read it); the marker is on the rect and d['tags'] == ['◀ last step']
    assert d['ecur'] == ['url(#ar-cur)']
    assert 'position: Code review (last step, done)' in d['legend']


_LAYOUT = r"""
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const svg=ids.flowwrap.children[0],boxes=[],frames=[];
walk(svg,n=>{
 if(n.tag==='rect'&&/gframe/.test(n.attrs['class']||''))frames.push(['x','y','width','height'].map(k=>+n.attrs[k]));
 if(n.tag!=='g'||!/^n-/.test(n.attrs['class']||''))return;
 const m=n.attrs.transform.match(/translate\(([-\d.]+),([-\d.]+)\)/),r=n.children.find(c=>c.tag==='rect');
 const title=n.attrs['class']==='n-ext'?'ext:'+n.children.find(c=>c.tag==='text').textContent:n.children.find(c=>c.tag==='title').textContent.split(' ')[0];
 const lines=n.children.filter(c=>c.tag==='text'&&!c.attrs['class']&&!/font-size:9px/.test(c.attrs.style||''));
 boxes.push({id:title,x:+m[1],y:+m[2],w:+r.attrs.width,h:+r.attrs.height,lines:lines.map(t=>t.textContent),
  fs:lines.map(t=>(t.attrs.style||'').match(/font-size:([\d.]+)px/)[1])});});
const gl=[];walk(svg,n=>{if(n.tag==='text'&&n.attrs['class']==='glabel')gl.push(n.textContent);});
console.log(JSON.stringify({w:+svg.attrs.width,h:+svg.attrs.height,boxes,frames,gl}));
"""


def test_flow_labels_one_font_size_boxes_fit(tmp_path):
    """t85 item 2: no per-node font shrink -- long labels wrap / widen the box; no box overlaps a box or a foreign frame."""
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sp, snap = _snap(sim, tmp_path)
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    stub = tp._STUB[:tp._STUB.index('function walk')] + _LAYOUT
    r = subprocess.run([node, '-e', stub, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    group = {n['id']: n['group'] for n in snap['flow']['nodes']}
    labels = {n['id']: n['label'] + (' (opt)' if n['optional'] else '') for n in snap['flow']['nodes']}
    boxes = d['boxes']
    assert len(boxes) == len(group)
    for b in boxes:
        if b['id'].startswith('ext:'):  # external boxes: WP31b's test_harness_monitor_external.py
            continue
        assert set(b['fs']) == {'11'}, b  # same size as the main-row labels ("Implement")
        assert ' '.join(b['lines']) == labels[b['id']] and len(b['lines']) <= 2
        assert max(len(l) for l in b['lines']) * 11 * 0.56 + 12 <= b['w'] + 0.5  # the text fits its box
        assert b['x'] >= 0 and b['y'] >= 0 and b['x'] + b['w'] <= d['w'] and b['y'] + b['h'] <= d['h']
    # the wrap check moves from fix_plan to fix_plan_review: the label "Re-plan" (was "Re-plan (opt)"-length, 2 lines) now
    # fits one line (WP2a C-LAYOUT label), "Re-plan review (opt)" still wraps to 2
    fix_plan = next(b for b in boxes if b['id'] == 'fix_plan_review')
    assert len(fix_plan['lines']) == 2

    def hit(a, b, gap=0):
        return a[0] < b[0] + b[2] + gap and b[0] < a[0] + a[2] + gap and a[1] < b[1] + b[3] + gap and b[1] < a[1] + a[3] + gap

    rects = [(b['x'], b['y'], b['w'], b['h']) for b in boxes]
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            assert not hit(a, b, 8), 'flow node boxes overlap or touch'
    frames = dict(zip(d['gl'], d['frames']))
    assert set(frames) - {'outside the flow'} == {'debug'}  # one loop group (was {'fixloop', 'debug'}, WP2a C-LAYOUT); the external pool frame: see test_harness_monitor_external.py
    for b, rc in zip(boxes, rects):
        if group.get(b['id'], 'external') == 'external':
            continue
        for g, fr in frames.items():
            inside = fr[0] <= rc[0] and fr[1] <= rc[1] and rc[0] + rc[2] <= fr[0] + fr[2] and rc[1] + rc[3] <= fr[1] + fr[3]
            assert inside if group[b['id']] == g else not hit(rc, fr), (b['id'], g)


_ARCS = r"""
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const svg=ids.flowwrap.children[0],arcs=[];
walk(svg,n=>{if(n.tag==='path'&&/\bbypass\b/.test(n.attrs['class']||''))arcs.push({d:n.attrs.d,cls:n.attrs['class'],
 title:n.children[0].textContent});});
console.log(JSON.stringify({h:+svg.attrs.height,arcs}));
"""


def test_debug_to_promote_bypass_arc(tmp_path):
    """Debug -> Promote+commit with fix-verify and the --stale sweep skipped: a visible bypass arc, inside the svg."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C04 && git commit -m fix')
    sp, snap = _snap(sim, tmp_path)
    _n, ed = _parts(snap)
    bp = ed[('dbg_debug', 'dbg_promote_commit')]  # new order: the skipped list gains dbg_code_gate (fix-verify -> gate -> sweep) and, R8, the loop Build+ULT stage
    assert bp['kind'] == 'bypass' and bp['skipped'] == ['dbg_build_ult', 'dbg_fix_verify', 'dbg_code_gate', 'dbg_rerun_stale'] and bp['current']
    assert ed[('dbg_debug', 'dbg_build_ult')]['state'] == 'idle'  # R8: the loop's first stage edge (no fix_verify bypass edge exists yet)
    assert ed[('dbg_rerun_stale', 'dbg_promote_commit')]['state'] == 'idle'
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    stub = tp._STUB[:tp._STUB.index('function walk')] + _ARCS
    r = subprocess.run([node, '-e', stub, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert len(d['arcs']) == 1  # D30: no Implement -> Debug bypass over the skipped Code review / smoke any more
    arc = next(a for a in d['arcs'] if 'dbg_fix_verify' in a['title'])
    assert 'e-cur' in arc['cls'] and 'dbg_fix_verify, dbg_code_gate, dbg_rerun_stale' in arc['title']  # new order: + dbg_code_gate
    ys = [float(v) for v in arc['d'].replace('M', ' ').replace('Q', ' ').split()[1::2]]
    # C-ROUTE (WP3): the loop row is one row, a forward same-row arc bows ABOVE it (was: below, when Debug sat in its own row)
    assert 0 < ys[1] < min(ys[0], ys[2]) and ys[1] < d['h']
