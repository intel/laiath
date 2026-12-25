# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A case below its passes_needed (1 of 2) is not a pass: header, table row and tier box count agree (plan K3/K4).

Fixture: the j60 V01 task (V01 smoke = tier0, V05 full = tier1, V15 full = tier1 not run); status_1220 has V01 and V05
at 2/2.  Same shape as external run 75, where V18 read `pass` with 1 of 2 passes while the header said 6.
"""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FX = HERE / 'fixtures' / 'j60_v01'
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import problems  # noqa: E402
from test_harness_monitor_j60_v01 import _task, _by_id  # noqa: E402

REFERENCE = HERE.parent / 'reference.md'
NODE = shutil.which('node')
TIERS = (['tier0'], ['tier1'], ['tier2'])


def _status():
    return json.loads((FX / 'status_1220.json').read_text(encoding='utf-8'))


def _entry(st, cid):
    return next(e for e in collect._entries(st) if e['id'] == cid)


def _sum_tiers(td, st):
    """tier0+tier1+tier2 pass sum over the status entries that are testset cases."""
    ids = set(collect._case_tiers(td)) & {str(e['id']) for e in collect._entries(st)}
    assert ids == {'V01', 'V05', 'V15'}
    return sum(collect.tier_counts(td, t)[0] for t in TIERS)


def test_one_of_two_case_agrees(tmp_path):
    base_st = _status()
    ctx0, v0 = _task(tmp_path / 'base', 'runs_1220.jsonl', None, base_st)
    td0 = ctx0.task_dir
    h0 = collect.header(ctx0)['cases_pass']
    t0_base = collect.tier_counts(td0, ['tier0'])
    assert _by_id(v0['committed']['rows'])['V01']['status'] == 'pass'
    assert h0 == 2

    one = copy.deepcopy(base_st)
    _entry(one, 'V01')['fresh_pass_count'] = 1
    ctx, v = _task(tmp_path / 'one', 'runs_1220.jsonl', None, one)
    rows = _by_id(v['committed']['rows'])
    assert rows['V01']['status'] == 'partial pass'
    assert (rows['V01']['passes'], rows['V01']['passes_needed']) == (1, 2)
    hdr = collect.header(ctx)['cases_pass']
    assert hdr == sum(1 for r in v['committed']['rows'] if r['status'] == 'pass')  # header and table agree
    assert hdr == h0 - 1 == 1
    t0 = collect.tier_counts(ctx.task_dir, ['tier0'])  # V01 is tier0
    assert t0 == (t0_base[0] - 1, t0_base[1])  # same delta as the header
    assert _sum_tiers(ctx.task_dir, one) == hdr  # build 75 shape: per-tier passes add up to the header

    # an entry lacking fresh_pass_count still counts and keeps status pass (A3, DA-6)
    nocount = copy.deepcopy(base_st)
    del _entry(nocount, 'V01')['fresh_pass_count']
    ctx2, v2 = _task(tmp_path / 'nocount', 'runs_1220.jsonl', None, nocount)
    assert _by_id(v2['committed']['rows'])['V01']['status'] == 'pass'
    assert collect.header(ctx2)['cases_pass'] == h0
    assert collect.tier_counts(ctx2.task_dir, ['tier0']) == t0_base


def test_pending_one_of_two_row_is_partial_pass(tmp_path):
    """RT-4: the uncommitted table uses the same `_case_status`: a pending record newer-covered by verify.json whose entry
    is a fresh PASS with fresh_pass_count 1 of passes_needed 2 reads `partial pass`, passes 1/2."""
    ctx, _v = _task(tmp_path, 'runs_1209.jsonl', 'pending_1209.jsonl', _status())
    verify = json.loads((FX / 'verify_1140.json').read_text(encoding='utf-8'))
    e = _entry(verify, 'V01')
    e.update(state='fresh', last_outcome='PASS', fresh_pass_count=1)  # verify.json (11:40:55) is newer than V01's last pending record
    (ctx.task_dir / 'validation-status.verify.json').write_text(json.dumps(verify), encoding='utf-8')
    p = _by_id(collect.validation_rows(ctx)['pending']['rows'])
    assert p['V01']['status'] == 'partial pass'
    assert (p['V01']['passes'], p['V01']['passes_needed']) == (1, 2)
    assert p['V05']['status'] == 'pass'  # 2/2 in the same file stays a pass


def test_off_testset_entry_counts_in_header_not_in_tiers(tmp_path):
    """RT-5: collect.header counts every status entry by `_case_pass` (collect.py:855), tier_counts only the testset
    cases (`_case_tiers`). A committed fresh PASS entry whose id is not in the testset is therefore counted in
    `header.cases_pass` and in no tier: header == sum of the per-tier pass counts + 1 (the build 75 shape without the
    off-testset entry has header == sum, see test_one_of_two_case_agrees)."""
    st = _status()
    extra = copy.deepcopy(_entry(st, 'V05'))
    extra['id'] = 'X99'
    st['taxonomy']['ult/kernel']['ci/t1-unit'].append(extra)
    ctx, _v = _task(tmp_path, 'runs_1220.jsonl', None, st)
    assert 'X99' not in collect._case_tiers(ctx.task_dir)
    tiers = sum(collect.tier_counts(ctx.task_dir, t)[0] for t in TIERS)
    assert tiers == 2
    assert collect.header(ctx)['cases_pass'] == tiers + 1 == 3


def test_problems_lists_committed_one_of_two_as_unsolved(tmp_path):
    """RT-7 (accepted plan risk): problems._committed_pass reads the committed row status, so a 1/2 case (`partial pass`)
    is no committed pass and a debug problem on it stays unsolved until the second pass lands."""
    ctx, _v = _task(tmp_path / 'two', 'runs_1220.jsonl', None, _status())
    assert problems._committed_pass(ctx, ['V01'], 0) is True  # 2/2: pass, last run after t0
    one = _status()
    _entry(one, 'V01')['fresh_pass_count'] = 1
    ctx1, _v1 = _task(tmp_path / 'one', 'runs_1220.jsonl', None, one)
    assert problems._committed_pass(ctx1, ['V01'], 0) is False


def _page_js(start, end):
    html = (HERE.parent / 'scripts' / 'static' / 'index.html').read_text(encoding='utf-8')
    return html[html.index(start):html.index(end)]


@pytest.mark.skipif(not NODE, reason='node not installed')
def test_pie_counts_partial_row():
    js = _page_js('function pieSlices', 'function pieSvg') + _page_js('function valRow', 'function pieSlices')
    full = '{status:"pass",passes:2,passes_needed:2}'
    part = '{status:"partial pass",passes:1,passes_needed:2}'
    old = '{status:"pass",passes:1,passes_needed:2}'  # an older snapshot's 1-of-2 row
    prog = ('function isRun(){return false;}\n' + js + '\nconsole.log(JSON.stringify(['
            'pieSlices([%s,%s]),pieSlices([%s,%s]),valRow(null)(%s),valRow(null)(%s)]));' % (full, part, part, old, part, full))
    out = json.loads(subprocess.run([NODE, '-e', prog], capture_output=True, text=True, encoding='utf-8', check=True).stdout)
    a, b, part_cls, full_cls = out
    assert [(s['name'], s['n']) for s in a['slices']] == [('pass', 1), ('partial pass', 1)]
    assert a['pass'] == 1 and a['total'] == 2
    assert a['slices'][1]['color'] == '#9ccfb0'  # right after pass
    assert len(b['slices']) == 1 and (b['slices'][0]['name'], b['slices'][0]['n']) == ('partial pass', 2)
    assert b['pass'] == 0
    assert 'done' not in part_cls.split() and 'done' in full_cls.split()


def _reference_all():
    mods = sorted((REFERENCE.parent / 'modules').glob('*.md'))
    return '\n\n'.join(p.read_text(encoding='utf-8') for p in [REFERENCE, *mods])


def test_reference_states_count_rule():
    ref = _reference_all()
    p = ref[ref.index('- `header.cases_pass`'):ref.index('Validation rows (both tables)')]
    assert '_case_pass' in p and 'partial pass' in p
    box = ref[ref.index('A box label ends in `(p/n)`'):ref.index('read from the committed validation-status.json')]
    assert '_case_pass' in box and 'partial pass' in box and 'header.cases_pass' in box


def test_reference_states_colour_and_cpass_rules():
    """RT-15: the box colour stays outcome-based while `(p/n)` uses the count rule; C-PASS (counts only, position
    unchanged) and the tier-order floor of a spanning sweep are named in reference.md."""
    ref = _reference_all()
    p = ref[ref.index('- `header.cases_pass`'):ref.index('Validation rows (both tables)')]
    assert 'The box colour stays outcome-based' in p and 'only the box `(p/n)` count uses the count rule' in p
    c = ref[ref.index('- Edge counts after a debug-loop return'):ref.index('- `subtasks.rows[].duration_s`')]
    assert 'C-PASS' in c and 'main-line `next` in-edge P -> X' in c
    assert 'did not carry an earlier act of X' in c and 'since X\'s previous act' in c
    assert 'counts (and `last`) only' in c and '`flow.position` and the credited edges are unchanged' in c
    assert 'Tier-order floor' in c and 'strictly increasing times in tier order' in c
