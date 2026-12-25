# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HM1a (plan section 15, R14): the first `CHECK-MODE: review` after a main-line Build+ULT is the Code review, not the
Code gate (flow.json code_review order-9 detector). One table-driven test over the shapes of plan WP-HM1a ULT row U1;
each scenario asserts the runs of the three nodes a `check` act can land on (code_review, dbg_code_gate, result_review),
so the node of every check act is pinned; a positive control removes the detector and shows the test would fail."""
import builtins
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import harness_sim as hs  # noqa: E402
from test_harness_monitor_debugloop import (PIN, _fix, _fix_brief, _prep_fail, _review, _smoke_fail,  # noqa: E402
                                            _snap_parts, _stage)

FLOW = HERE.parent / 'scripts' / 'flow.json'
REVIEW_NODES = ('code_review', 'dbg_code_gate', 'result_review')
COMMIT = 'git add -A && git commit -q -m wp'
HEAD = 'eea920561352e865e3949c5a6809a8ebc1b024eb'
PROMOTE_ONLY = hs.TASKRUN.replace('validation_status.py run ', 'validation_status.py promote ') + ' --target C04'


def _rel(sim):
    return sim.td.relative_to(sim.root / 'laiath').as_posix()


def _stage_k(sim, k, handback='stage done'):
    sim.agent('implement', f'SUBTASK: t9\nWP-BRIEF: {_rel(sim)}/wp/WP-BUILD-ULT-{k}.md', [('Edit', dict(file_path='b.rs'))],
              handback=handback)


def _debug(sim, handback=None):
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))],
              handback=handback or hs.FIXED('C04'))


def _sim(tmp_path, wps=1):
    sim = hs.Sim(tmp_path / 'w', elapsed=8000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, wps)
    return sim


def _pin(sim):
    sim.main_bash(f'git add c.rs && S=$({PIN}) && echo S=$S')


# ---- scenarios: each builds the run and returns the sim; the table below names the expected review-node runs ----

def _a1(tmp_path, closer):
    """Main-line stage, debug (NEXT: build-ult), the stage re-run, then the main review after `closer`."""
    sim = _sim(tmp_path, 2)
    _stage_k(sim, 4)
    _debug(sim, 'Observed: x\nRoot cause: y\nVerdict: fixed\nNEXT: build-ult ' + f'{_rel(sim)}/wp/WP-BUILD-ULT-4.md')
    _stage_k(sim, 4)
    closer(sim)
    _review(sim, 'abc100')
    return sim


def _a1_commit(tmp_path):
    return _a1(tmp_path, lambda s: s.main_bash(COMMIT))


def _a1_pin(tmp_path):
    return _a1(tmp_path, _pin)


def _a2i(tmp_path, shape):
    """test_pinned_review_is_code_gate shapes with a main-line stage between the implement WP and the first review."""
    sim = _sim(tmp_path, 1)
    _stage_k(sim, 1)
    sim.main_bash(COMMIT)
    _review(sim, 'abc100')
    _smoke_fail(sim)
    _debug(sim)
    if shape == 'post_commit_fix_verify':
        _stage(sim)
    if shape == 'pin_call_failed':
        sim.main_bash(f'S=$({PIN}); echo S=$S; ls missing.md', err=True)
    else:
        _pin(sim)
    _review(sim, HEAD)
    sim.main_bash('git commit -q -m fix1')
    if shape == 'post_commit_fix_verify':
        sim.runner(f'{hs.TASKRUN} C04', handback='C04 PASS')
    return sim


def _a2ii(tmp_path):
    """No-testset fix loop: the review writes a FIX brief, fix implement, loop stage, pin, second review."""
    sim = _sim(tmp_path, 1)
    _stage_k(sim, 4)
    _fix_brief(sim)
    _fix(sim)
    _stage_k(sim, 4)
    _pin(sim)
    _review(sim, 'abc200')
    return sim


def _a2iii(tmp_path):
    sim = _sim(tmp_path, 1)
    _stage_k(sim, 4)
    _prep_fail(sim)
    _debug(sim)
    _pin(sim)
    _review(sim, 'abc300')
    return sim


def _a2iv(tmp_path):
    sim = _sim(tmp_path, 1)
    _stage_k(sim, 4)
    _debug(sim)
    sim.main_bash(f'{hs.TASKRUN} C04')
    _pin(sim)
    _review(sim, 'abc400')
    return sim


def _a2v(tmp_path):
    """The real KEY-REVIEW chain: a testset-only promote has no commit; the key review is `review <HEAD>` + a KEY-REVIEW line."""
    sim = _sim(tmp_path, 1)
    _stage_k(sim, 4)
    _review(sim, 'abc100')
    _smoke_fail(sim)
    _debug(sim, 'Observed: x\nVerdict: TESTSET-WRONG C04\nNEXT: plan re-plan TESTSET-WRONG C04')
    sim.agent('plan', 'Re-plan TESTSET-WRONG C04', [('Edit', dict(file_path='plan.md'))], handback='disposed')
    sim.main_bash(f'{hs.TASKRUN} C04')
    sim.main_bash(PROMOTE_ONLY)
    sim.agent('check', f'CHECK-MODE: review {HEAD}\nKEY-REVIEW: C04', [('Read', dict(file_path='a.rs')),
                                                                       hs.mf.record_call('review', 'clear')],
              handback=hs.CHECK_CLEAR)
    return sim


def _a3(tmp_path, quote):
    """A gate prompt that quotes a review line (own line at column 0, or mid-line) is the Result gate."""
    sim = _sim(tmp_path, 1)
    _stage_k(sim, 4)
    sim.agent('check', f'CHECK-MODE: gate abc900\n{quote}', [('Read', dict(file_path='a.rs')),
                                                              hs.mf.record_call('gate', 'clear')],
              handback=hs.CHECK_CLEAR)
    return sim


def _rv(code_review=0, dbg_code_gate=0, result_review=0):
    return dict(code_review=code_review, dbg_code_gate=dbg_code_gate, result_review=result_review)


SCENARIOS = [
    ('a1', _a1_commit, _rv(code_review=1), dict(build_ult=2, dbg_build_ult=0)),
    ('a1-pin', _a1_pin, _rv(code_review=1), dict(build_ult=2, dbg_build_ult=0)),
    ('a2-i-debug_proof', lambda p: _a2i(p, 'debug_proof'), _rv(code_review=1, dbg_code_gate=1), {}),
    ('a2-i-post_commit_fix_verify', lambda p: _a2i(p, 'post_commit_fix_verify'), _rv(code_review=1, dbg_code_gate=1), {}),
    ('a2-i-pin_call_failed', lambda p: _a2i(p, 'pin_call_failed'), _rv(code_review=1, dbg_code_gate=1), {}),
    ('a2-ii', _a2ii, _rv(code_review=1, dbg_code_gate=1), {}),
    ('a2-iii', _a2iii, _rv(dbg_code_gate=1), {}),
    ('a2-iv', _a2iv, _rv(dbg_code_gate=1), {}),
    ('a3', lambda p: _a3(p, 'CHECK-MODE: review abc'), _rv(result_review=1), {}),
    ('a3-midline', lambda p: _a3(p, 'see CHECK-MODE: review abc'), _rv(result_review=1), {}),
]


def _nodes(sim, tmp_path, name='a', flow=None, monkeypatch=None):
    """Review-node runs (and the full node dict) of a snapshot, optionally over a flow.json copy: the monitor opens
    `flow.json` by path (collect `_flow_res` / `flow_section`), so that one open is redirected to the copy."""
    out = tmp_path / name
    out.mkdir(parents=True, exist_ok=True)
    if flow is None:
        _snap, nodes, _ed = _snap_parts(sim, out)
        return nodes
    alt = out / 'flow-copy.json'
    alt.write_text(json.dumps(flow), encoding='utf-8')
    real_open, target = builtins.open, FLOW.resolve()

    def fake_open(file, *a, **k):
        try:
            if Path(file).resolve() == target:
                file = alt
        except (TypeError, OSError):
            pass
        return real_open(file, *a, **k)
    with monkeypatch.context() as m:
        m.setattr(builtins, 'open', fake_open)
        _snap, nodes, _ed = _snap_parts(sim, out)
    return nodes


def _runs(nodes, ids=REVIEW_NODES):
    return {n: nodes[n]['runs'] for n in ids}


def _without_detector():
    flow = json.loads(FLOW.read_text(encoding='utf-8'))
    cr = next(n for n in flow['nodes'] if n['id'] == 'code_review')
    assert [d['order'] for d in cr['detect']] == [9, 11]
    cr['detect'] = [d for d in cr['detect'] if d['order'] != 9]
    return flow


@pytest.mark.parametrize('name,build,review,extra', SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_review_after_main_line_stage(tmp_path, name, build, review, extra):
    sim = build(tmp_path)
    nodes = _nodes(sim, tmp_path)
    assert _runs(nodes) == review, name
    assert _runs(nodes, tuple(extra)) == extra, name


def test_key_review_chain_unchanged_by_detector(tmp_path, monkeypatch):
    """a2-v: the earlier review and smoke acts close the window, so the KEY-REVIEW act lands where it did without the
    order-9 detector."""
    sim = _a2v(tmp_path)
    with_det = _runs(_nodes(sim, tmp_path, 'with'))
    sim.flush = lambda: None  # the same tree for both computes: a second flush would append another user message
    without = _runs(_nodes(sim, tmp_path, 'without', _without_detector(), monkeypatch))
    assert with_det == without
    assert sum(with_det.values()) == 2  # the first review and the KEY-REVIEW act, both on review nodes


def test_positive_control_detector_is_load_bearing(tmp_path, monkeypatch):
    """Mutated input: without the order-9 detector the pinned main review (a1-pin) is the Code gate, so the a1-pin row
    of the table fails; the stage row sits on build_ult either way."""
    sim = _a1_pin(tmp_path)
    mutated = _runs(_nodes(sim, tmp_path, 'mut', _without_detector(), monkeypatch))
    assert mutated != _rv(code_review=1)
    assert mutated == _rv(dbg_code_gate=1)
