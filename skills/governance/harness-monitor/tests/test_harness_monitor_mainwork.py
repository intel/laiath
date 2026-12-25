# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L50 (WP30c): Main hands-on classification through the real hook, hook loading, not-executed calls, user events,
`by_user` entry cause and talk edge (plan R5b D38a-D44)."""
import json
import sys
from argparse import Namespace
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import harness_sim as hs  # noqa: E402
import main_work as mw  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

mf = hs.mf
CWD = 'C:/work/repo'


@pytest.fixture(autouse=True)
def _fresh_hook_cache(monkeypatch):
    monkeypatch.setattr(mw, '_HOOKS', {})


def _hook():
    hook, status, _p = mw.load_hook(None)
    assert hook is not None, status
    return hook


# ---------------------------------------------------------------- (1) classifier through the real hook

CLASS_ROWS = [
    ('Read', dict(file_path=CWD + '/laiath/crates/x.rs'), 'source read'),
    ('Read', dict(file_path='C:\\work\\repo\\laiath\\crates\\x.rs'), 'source read'),
    ('Read', dict(file_path='.laiath/tasks/t/plan.md'), None),
    ('Bash', dict(command='cd laiath && cargo test'), 'cargo'),
    ('Bash', dict(command='git commit -m x'), None),
    ('Bash', dict(command='python .laiath/scripts/subtasks.py add --owner implement'), None),
    ('Bash', dict(command='sed -i s/a/b/ laiath/x.rs'), 'source edit'),
    ('Grep', dict(pattern='x'), 'repo-root search'),
    ('Grep', dict(pattern='x', path='laiath/crates'), 'source read'),
    ('Bash', dict(command='sleep 900'), None),
    ('Bash', dict(command='python .laiath/scripts/check_verdict.py record .laiath/tasks/t --mode review'), 'check verdict'),
    ('Agent', dict(subagent_type='plan', prompt='x'), None),
    ('Bash', dict(command='bash .laiath/scripts/remote_client_exec.sh run'), 'gpu exec'),
    # D40d / D40e
    ('Bash', dict(command='cd /c/tmp && sed -i s/a/b/ x.py'), 'outside the repo'),
    ('Bash', dict(command='cat /c/tmp/x.py | head'), 'outside the repo'),
    ('Bash', dict(command='cat /c/work/repo/laiath/x.rs'), 'source read'),
    ('Bash', dict(command='cat c:/work/repo/laiath/x.rs'), 'source read'),
    ('Bash', dict(command='cat C:\\work\\repo\\laiath\\x.rs'), 'source read'),
    ('Edit', dict(file_path='C:\\tmp\\x.py', old_string='a', new_string='b'), 'outside the repo'),
    ('Read', dict(file_path='c:/work/repo/laiath/x.rs'), 'source read'),
    ('Write', dict(file_path='.laiath/tasks/t/plan.md', content='ESCALATION-RESOLVED'), 'escalation record'),
    ('Write', dict(file_path='.laiath/tasks/t/check-verdicts.jsonl', content='{}'), 'check verdict'),
    ('Edit', dict(file_path='.laiath/tasks/t/plan.md', old_string='a', new_string='b'), None),
    # FIX33: only D40d path token forms count
    ('Bash', dict(command='grep -n "' + "'/api" + '" skills/x/server.py'), 'source read'),
    ('Bash', dict(command="diff laiath/a.rs ../x/a.rs; sed 's/=.*//' laiath/b.rs"), 'source read'),
    ('Bash', dict(command='cat <<EOF\n/c/tmp/x\nEOF\nsed -i s/a/b/ laiath/x.rs'), 'source edit'),
]


@pytest.mark.parametrize('name,inp,want', CLASS_ROWS, ids=[f'{i}-{r[0]}' for i, r in enumerate(CLASS_ROWS)])
def test_classifier_matrix(name, inp, want):
    assert mw.classify(_hook(), name, inp, CWD) == want


def test_posix_cwd_token_form():
    h = _hook()
    assert mw.classify(h, 'Bash', dict(command='cat /tmp/x.rs'), '/work/laiath') == 'outside the repo'
    assert mw.classify(h, 'Bash', dict(command="sed 's/=.*//' laiath/x.rs"), '/work/laiath') == 'source read'


def test_scan_cache_one_key_per_path(tmp_path):
    f = tmp_path / 'm.jsonl'
    f.write_text(mf._jl([mf._user(1000, 'a')]), encoding='utf-8')
    mw._scan(f)
    f.write_text(mf._jl([mf._user(1000, 'a'), mf._user(1001, 'bb')]), encoding='utf-8')
    mw._scan(f)
    assert len([k for k in mw._SCAN if k[0] == str(f)]) == 1


def test_external_nodes_carry_external_key(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    _s, nodes, _e = _snap_edges(sim, tmp_path)
    assert nodes['end_user']['external'] == 'user' and nodes['main_agent']['external'] == 'main'


def test_classifier_ignores_claude_project_dir(monkeypatch):
    monkeypatch.setenv('CLAUDE_PROJECT_DIR', 'C:/elsewhere')
    got = [mw.classify(_hook(), n, i, CWD) for n, i, _w in CLASS_ROWS]
    assert got == [w for _n, _i, w in CLASS_ROWS]


def test_module_has_no_verdict_call_and_loads_lazily():
    src = (HERE.parent / 'scripts' / 'main_work.py').read_text(encoding='utf-8')
    import re
    assert not re.search(r'\bverdict\(', src) and 'spec_from_file_location' in src and 'redirect_stdout' in src
    for mod in ('collect.py', 'flow_state.py'):  # the hook is never imported at module import time
        assert 'spec_from_file_location' not in (HERE.parent / 'scripts' / mod).read_text(encoding='utf-8')


# ---------------------------------------------------------------- (3) hook loader

def _hook_file(root, body):
    p = Path(root) / '.claude' / 'hooks' / 'headless-main-gate.py'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding='utf-8')
    return p


OK_HOOK = ('print("noise")\n'
           'def bash_verdict(c, p=""):\n    return None\n')


def test_loader_prefers_the_runs_own_hook(tmp_path, capsys):
    p = _hook_file(tmp_path, OK_HOOK)
    hook, status, hp = mw.load_hook(tmp_path)
    assert status == 'ok' and Path(hp) == p and hook.bash_verdict('x') is None
    assert capsys.readouterr().out == ''  # import stdout swallowed


def test_loader_falls_back_to_the_monitor_repo(tmp_path):
    hook, status, hp = mw.load_hook(tmp_path)  # no hook under tmp_path
    assert status == 'ok' and hook is not None
    assert Path(hp) == Path(mw.__file__).resolve().parents[4] / '.claude' / 'hooks' / 'headless-main-gate.py'


def test_loader_missing_everywhere(monkeypatch, tmp_path):
    monkeypatch.setattr(mw, 'hook_candidates', lambda laiath: [tmp_path / 'nope.py'])
    hook, status, hp = mw.load_hook(tmp_path)
    assert hook is None and status.startswith('unavailable') and hp == ''
    res = mw.classify_run(SimpleNamespace(run=None, args=Namespace(laiath=None), layout={}))
    assert res['hands_on'] == 0 and res['items'] == []


def test_loader_systemexit_is_unavailable_and_no_second_try(tmp_path):
    _hook_file(tmp_path, 'import sys\nsys.exit(0)\n')
    hook, status, hp = mw.load_hook(tmp_path)
    assert hook is None and status.startswith('unavailable: SystemExit') and hp.endswith('headless-main-gate.py')
    assert str(tmp_path).replace('\\', '/') in hp.replace('\\', '/')  # the monitor repo's hook is not tried afterwards


def test_loader_restores_sys_path_and_pops_hook_errors(tmp_path, monkeypatch):
    # an earlier test in the same pytest process (e.g. .claude/hooks/tests) may have imported _hook_errors
    monkeypatch.delitem(sys.modules, '_hook_errors', raising=False)
    _hook_file(tmp_path, 'import sys, os\nsys.path.insert(0, "/zz-hook")\nimport _hook_errors\n')
    (tmp_path / '.claude' / 'hooks' / '_hook_errors.py').write_text('X = 1\n', encoding='utf-8')
    before = list(sys.path)
    assert '_hook_errors' not in sys.modules
    hook, status, _hp = mw.load_hook(tmp_path)
    assert sys.path == before and '_hook_errors' not in sys.modules


# ---------------------------------------------------------------- (4') not-executed calls, degraded

def _main_agent(calls, results, mismatch=False):
    """calls = [(name, input)]; results = {index: (is_error, text)}."""
    ids = [f'id{i}' for i in range(len(calls))]
    seq = [(100.0 + i, n, inp, 'm') for i, (n, inp) in enumerate(calls)]
    tu = OrderedDict((ids[i], (n, inp)) for i, (n, inp) in enumerate(calls))
    if mismatch:
        tu.pop(ids[0])
    return SimpleNamespace(aid='MAIN', seq=seq, tu=tu, results={ids[i]: r for i, r in results.items()})


def _classify_run(agent, monkeypatch):
    monkeypatch.setattr(mw, 'session_cwd', lambda p: CWD)
    ctx = SimpleNamespace(run=SimpleNamespace(agents={'MAIN': agent}), args=Namespace(laiath=None), layout={'main_jsonl': None})
    return mw.classify_run(ctx)


NOT_EXEC = [
    ('denied by headless-main-gate', 'PreToolUse:Bash hook error: [x]: headless-main-gate: main is the orchestrator'),
    ('denied by [DISPATCH GATE] A level-2 card', 'PreToolUse:Bash hook error: [DISPATCH GATE] A level-2 card: needs brief'),
    ('denied by permission', 'Permission to use Bash has been denied.'),
    ('rejected by the user', "The user doesn't want to proceed with this tool use."),
    ('not executed (tool error)', '<tool_use_error>File does not exist.</tool_use_error>'),
]


@pytest.mark.parametrize('why,text', NOT_EXEC, ids=[w for w, _t in NOT_EXEC])
def test_not_executed_shapes(why, text, monkeypatch):
    a = _main_agent([('Read', dict(file_path=CWD + '/laiath/x.rs'))], {0: (True, text)})
    r = _classify_run(a, monkeypatch)
    assert r['status'] == 'ok' and r['hands_on'] == 0 and r['hands_on_denied'] == 1
    it = r['items'][0]
    assert it['denied'] is True and it['why'] == why and it['node'] is None and it['class'] == 'source read'


def test_executed_error_is_counted_and_mixed_totals(monkeypatch):
    calls = [('Bash', dict(command='cargo test')), ('Read', dict(file_path=CWD + '/laiath/x.rs')),
             ('Bash', dict(command='git status')), ('Bash', dict(command='cargo build'))]
    a = _main_agent(calls, {0: (True, 'Exit code 1\nerror'), 1: (False, 'fn main'),
                            3: (True, 'PreToolUse:Bash hook error: [headless-main-gate]: deny')})
    r = _classify_run(a, monkeypatch)
    assert [(i['class'], i['denied'], i['why']) for i in r['items']] == [
        ('cargo', False, ''), ('source read', False, ''), ('cargo', True, 'denied by headless-main-gate')]
    assert (r['hands_on'], r['hands_on_denied']) == (2, 1)
    blk = mw.block(r)
    assert [i['t'] for i in blk['items']] == [103.0, 101.0, 100.0] and blk['truncated'] == 0 and blk['status'] == 'ok'


def test_seq_tu_mismatch_is_degraded(monkeypatch):
    a = _main_agent([('Bash', dict(command='cargo test')), ('Read', dict(file_path=CWD + '/laiath/x.rs'))],
                    {0: (True, 'headless-main-gate deny')}, mismatch=True)
    r = _classify_run(a, monkeypatch)
    assert r['status'] == 'degraded: seq/tu mismatch' and r['hands_on'] == 0 and r['hands_on_denied'] == 0
    assert len(r['items']) == 2 and all(i['denied'] is False and i['why'] == 'not counted: seq/tu mismatch' for i in r['items'])


def test_items_capped_at_100(monkeypatch):
    calls = [('Read', dict(file_path=CWD + f'/laiath/x{i}.rs')) for i in range(105)]
    r = _classify_run(_main_agent(calls, {}), monkeypatch)
    blk = mw.block(r)
    assert len(blk['items']) == 100 and blk['truncated'] == 5 and blk['items'][0]['t'] == 204.0


# ---------------------------------------------------------------- (5') user events

def _tr(t, text):
    return {'type': 'user', 'timestamp': mf._iso(t), 'message': {'content': text}}


def _events(tmp_path, recs):
    p = tmp_path / 'main.jsonl'
    p.write_text(mf._jl(recs), encoding='utf-8')
    return mw.summary(mw.user_events(p)), p


def test_user_events_fixture(tmp_path):
    recs = [
        dict(_tr(1000, 'str message'), cwd='C:\\work\\repo'),
        mf._user(1001, 'text block message'),
        mf._result(1002, 'tX', 'tool output'),
        _tr(1003, '<task-notification>done</task-notification>'),
        dict(mf._user(1004, 'meta text'), isMeta=True),
        {'type': 'attachment', 'timestamp': mf._iso(1005), 'attachment': {'type': 'queued_command', 'prompt': 'queued message'}},
        mf._user(1006, '[Request interrupted by user]'),
        mf._user(1007, '[Request interrupted by user for tool use]'),
        mf._asst(1008, 'a1', [mf._tu('q1', 'AskUserQuestion', questions=[])]),
        dict(mf._result(1009, 'q1', 'The user answered: x'), toolUseResult={'questions': [], 'answers': {'q': 'x'}}),
        mf._asst(1010, 'a2', [mf._tu('q2', 'AskUserQuestion', questions=[])]),
        dict(mf._result(1011, 'q2', "The user doesn't want to proceed", err=True), toolUseResult='rejected'),
    ]
    s, p = _events(tmp_path, recs)
    assert s['messages'] == 3 and s['interrupts'] == 2 and s['answers'] == 1
    assert s['last_kind'] == 'answer' and s['last_t'] == mw.collect._its(mf._iso(1009))
    assert mw.session_cwd(p) == 'C:\\work\\repo' and len(mw.user_messages(p)) == 3


def _rec(text, origin=None, attach=False, meta=False):
    if attach:
        at = {'type': 'queued_command', 'prompt': text}
        if origin:
            at['origin'] = origin
        return {'type': 'attachment', 'timestamp': mf._iso(1000), 'attachment': at}
    r = _tr(1000, text)
    if origin:
        r['origin'] = origin
    return r


D39A = [
    (_rec('Another Claude session sent a message: hi'), 0),
    (_rec('hello', {'kind': 'peer'}), 0),
    (_rec('<task-notification>x</task-notification>', {'kind': 'task-notification'}), 0),
    (_rec('typed by the user', {'kind': 'human'}), 1),
    (_rec('auto go on', {'kind': 'auto-continuation'}), 0),
    (_rec('<task-notification>x', attach=True), 0),
    (_rec('<agent-message from=x>y</agent-message>', attach=True), 0),
    (_rec('35 background agents were stopped by the user', attach=True), 0),
    (_rec('queued typed', {'kind': 'human'}, attach=True), 1),
    (_rec('queued peer', {'kind': 'peer'}, attach=True), 0),
    (_rec('<command-name>/goal</command-name>\n<command-message>goal</command-message>'), 1),
    (_rec('plain no origin'), 1),
    (_rec('[Request interrupted by user]'), 0),
]


@pytest.mark.parametrize('rec,n', D39A, ids=[str(i) for i in range(len(D39A))])
def test_d39a_message_rule(tmp_path, rec, n):
    s, _p = _events(tmp_path, [rec])
    assert s['messages'] == n


# ---------------------------------------------------------------- (5') by_user, D38a, talk edge through a sim run

def _snap_edges(sim, tmp_path):
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    return snap, nodes, ed


def test_entry_by_user_and_talk_edge(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.main.append(mf._user(sim.t - 8, 'please debug the crash'))  # between the implement's end and the debug's start
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{hs.TASKRUN} C04')
    snap, nodes, ed = _snap_edges(sim, tmp_path)
    en = ed[('main_agent', 'dbg_debug')]
    assert en['kind'] == 'entry' and en['count'] == 1 and en['by_user'] == 1
    talk = ed[('end_user', 'main_agent')]
    assert talk['count'] == 3 and talk['state'] == 'active'  # start, the typed message, the sim's closing record
    eu = nodes['end_user']
    assert eu['runs'] == 3 and eu['user_events']['messages'] == 3 and eu['user_events']['answers'] == 0
    assert nodes['main_agent']['hands_on'] == 0 and nodes['main_agent']['hands_on_denied'] == 0
    assert all(n['hands_on'] == 0 for n in nodes.values())
    assert snap['flow']['main_work']['status'] in ('ok',) and snap['flow']['main_work']['items'] == []


def test_entry_without_user_message_has_by_user_0(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{hs.TASKRUN} C04')
    _s, _n, ed = _snap_edges(sim, tmp_path)
    assert ed[('main_agent', 'dbg_debug')]['count'] == 1 and ed[('main_agent', 'dbg_debug')]['by_user'] == 0


def test_d38a_parallel_running_earlier_act_does_not_move_the_window(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    t_y = sim.t
    sim.agent('implement', 'SUBTASK: t2\nWP-BRIEF: .laiath/tasks/%s/wp/WP2.md' % hs.TASK, [('Edit', dict(file_path='f2.rs'))],
              handback='WP2 done', dur=300)
    sim.t = t_y + 100  # a debug starts while that implement is still working (its end is t_y + 300)
    sim.main.append(mf._user(t_y + 50, 'try the debug route'))
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{hs.TASKRUN} C04')
    _s, _n, ed = _snap_edges(sim, tmp_path)
    en = ed[('main_agent', 'dbg_debug')]
    assert en['count'] == 1 and en['by_user'] == 1


# ---------------------------------------------------------------- (6') D48 during / during_summary (L57)

def _it(t, denied=False, cls='source read'):
    return dict(t=float(t), node=None, tool='Read', call='x', denied=denied, why='w', **{'class': cls})


def _ag(aid, t0, t1, running=False):
    return dict(aid=aid, type='implement', t0=float(t0), t1=float(t1), running=running, segments=[])


def _act(aid, t):
    return dict(aid=aid, t=float(t))


# flow order: implement before fix_plan (alphabetical order is the reverse)
ACTS = OrderedDict([('implement', []), ('fix_plan', []), ('dbg_debug', [])])


def _acts(**per):
    a = OrderedDict((k, []) for k in ACTS)
    for nid, lst in per.items():
        a[nid] = [_act(x, t) for x, t in lst]
    return a


def _during(items, agents, acts, now=1000.0):
    mw.during(items, agents, acts, now)
    return [(i['during']['rel'], i['during']['nodes']) for i in items]


def test_during_rows():
    # (a) one span holds t
    assert _during([_it(15)], [_ag('a', 10, 20)], _acts(implement=[('a', 10)])) == [('in', ['implement'])]
    # (b) two spans: both nodes in flow order (fix_plan listed first by agent order, implement first by flow)
    ag = [_ag('p', 10, 30), _ag('i', 12, 28)]
    ac = _acts(fix_plan=[('p', 10)], implement=[('i', 12)])
    assert _during([_it(20)], ag, ac) == [('in', ['implement', 'fix_plan'])]
    # (c) gap after an act; (d) before every act
    ac = _acts(implement=[('a', 10)])
    assert _during([_it(50), _it(5)], [_ag('a', 10, 20)], ac) == [('after', ['implement']), ('before', [])]
    # (e) running agent: t1 < t <= now is still in
    assert _during([_it(60)], [_ag('a', 10, 20, running=True)], ac, now=100.0) == [('in', ['implement'])]
    assert _during([_it(60)], [_ag('a', 10, 20)], ac, now=100.0) == [('after', ['implement'])]
    # (f) denied and outside-the-repo items get during; node / why unchanged
    items = [_it(15, denied=True), _it(15, cls='outside the repo')]
    assert _during(items, [_ag('a', 10, 20)], ac) == [('in', ['implement'])] * 2
    assert all(i['node'] is None and i['why'] == 'w' for i in items)
    # (g) an agent with no credited act is ignored
    assert _during([_it(15), _it(40)], [_ag('a', 10, 20), _ag('u', 12, 50)], ac) == [('in', ['implement']), ('after', ['implement'])]
    # (h) credited node changes mid-span: the node at t
    ac = _acts(implement=[('a', 10)], fix_plan=[('a', 30)])
    assert _during([_it(20), _it(35)], [_ag('a', 10, 40)], ac) == [('in', ['implement']), ('in', ['fix_plan'])]
    # (i) summary: non-denied only, sums to hands_on, sorted count desc then first time, not cut by the 100-item cap
    # count tie (3 vs 3): the 'after' items are listed first, so list order would put 'after' ahead; first item time must decide
    items = [_it(50) for _ in range(3)] + [_it(5 + i * 0.01) for i in range(105)] + [_it(15) for _ in range(3)] + [_it(15, denied=True)]
    mw.during(items, [_ag('a', 10, 20)], _acts(implement=[('a', 10)]), 1000.0)
    res = dict(status='ok', hook_path='', items=items, hands_on=sum(1 for i in items if not i['denied']), hands_on_denied=1)
    blk = mw.block(res)
    assert len(blk['items']) == 100 and blk['truncated'] == len(items) - 100
    sm = blk['during_summary']
    assert sum(d['count'] for d in sm) == res['hands_on']
    assert [(d['rel'], d['nodes'], d['count']) for d in sm] == [('before', [], 105), ('in', ['implement'], 3), ('after', ['implement'], 3)]
    # (j) degraded: items keep during, summary [], hands_on 0
    items = [_it(5), _it(15), _it(50)]
    mw.during(items, [_ag('a', 10, 20)], _acts(implement=[('a', 10)]), 1000.0)
    blk = mw.block(dict(status='degraded: seq/tu mismatch', hook_path='', items=items, hands_on=0, hands_on_denied=0))
    assert [i['during']['rel'] for i in blk['items']] == ['after', 'in', 'before'] and blk['during_summary'] == []
