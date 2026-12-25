# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP-HM2 (HG-034): flow detect bash_re accepts quoted env-assignment prefix words."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import flow_state  # noqa: E402

_FLOW = json.loads((Path(__file__).resolve().parent.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
_NODES = {n['id']: n for n in _FLOW['nodes']}
_PFX = "MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' "
_VS = 'python .laiath/scripts/validation_status.py run .laiath/tasks/T '


def _hit(node, cmd):
    return any(re.search(d['bash_re'], cmd, re.M) for d in _NODES[node].get('detect', ()) if d.get('bash_re'))


def test_quoted_prefix_tier_nodes():
    for lead in ('', 'cd /d/x && '):
        assert _hit('smoke', lead + _PFX + _VS + '--tier tier0 --detach')
        assert _hit('full', lead + _PFX + _VS + '--tier tier1 --detach')
        assert _hit('full', lead + _PFX + _VS + '--remaining --detach')
        assert _hit('tier2', lead + _PFX + _VS + '--tier tier2 --detach')
        assert _hit('smoke', lead + _PFX + 'FOO="a b" ' + _VS + '--tier tier0')


def test_plain_command_still_matches():
    assert _hit('smoke', _VS + '--tier tier0 --detach')
    assert _hit('full', _VS + '--tier tier1')


def test_command_word_inside_echo_argument_does_not_match():
    assert not _hit('smoke', 'echo "validation_status.py run x --tier tier0"')
    assert not _hit('smoke', "echo 'validation_status.py run x --tier tier0'")


# RT-28: every flow.json detect bash_re that carries the quoted prefix-word idiom, with the command it must detect.
_IDIOM = "'[^']*'"
_NEW = r"""(?:(?:[^\s;&|()'"#]|'[^']*'|"[^"]*")+\s+)*?"""
_OLD = r"""(?:[^\s;&|()'"#]+\s+)*?"""
_VSP = 'python .laiath/scripts/validation_status.py '
_T = ' .laiath/tasks/T'
_CMDS = {
    ('plan_review', 4): _VSP + 'probe' + _T,
    ('fix_plan_review', 4): _VSP + 'probe' + _T,
    ('prep', 0): _VSP + 'run' + _T + ' --tier prep',
    ('prep', 1): _VSP + 'run' + _T + ' --tier prep',
    ('prep', 2): _VSP + 'run' + _T + ' case-a',
    ('prep', 3): _VSP + 'run' + _T + ' case-a',
    ('smoke', 0): _VSP + 'run' + _T + ' --tier tier0',
    ('smoke', 1): _VSP + 'run' + _T + ' --tier tier0',
    ('full', 0): _VSP + 'run' + _T + ' --tier tier1',
    ('full', 1): _VSP + 'run' + _T + ' --tier tier1',
    ('full', 2): _VSP + 'run' + _T + ' --remaining',
    ('full', 3): _VSP + 'run' + _T + ' --remaining',
    ('tier2', 0): _VSP + 'run' + _T + ' --tier tier2',
    ('tier2', 1): _VSP + 'run' + _T + ' --tier tier2',
    ('finish', 0): 'python .laiath/scripts/task.py finish',
    ('dbg_fix_verify', 0): _VSP + 'run' + _T + ' case-a',
    ('dbg_fix_verify', 1): _VSP + 'run' + _T + ' case-a',
    ('dbg_fix_verify', 2): _VSP + 'run' + _T + ' --at-base case-a',
    ('dbg_fix_verify', 3): _VSP + 'run' + _T + ' case-a',
    ('dbg_fix_verify', 4): _VSP + 'run' + _T + ' case-a',
    ('dbg_fix_verify', 5): _VSP + 'run' + _T + ' case-a',
    ('dbg_rerun_stale', 0): _VSP + 'run' + _T + ' --stale --target X',
    ('dbg_rerun_stale', 1): _VSP + 'run' + _T + ' --stale --target X',
    ('dbg_promote_commit', 0): _VSP + 'promote' + _T + ' --target X',
    ('dbg_promote_commit', 1): _VSP + 'promote' + _T + ' --target X',
    ('dbg_promote_commit', 2): _VSP + 'promote' + _T + ' --target X',
    ('dbg_promote_commit', 3): _VSP + 'promote' + _T + ' --target X',
}


def _enumerate():
    out = {}
    for n in _FLOW['nodes']:
        for i, d in enumerate(n.get('detect', ())):
            if _IDIOM in (d.get('bash_re') or ''):
                out[(n['id'], i)] = d['bash_re']
    return out


_FOUND = _enumerate()


def _search(rx, cmd):
    return re.search(rx, flow_state._match_text(cmd), re.M)


def _prefixed_ok(rx, cmd):
    pre = "MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' FOO=\"a b\" "
    return all(_search(rx, lead + pre + cmd) for lead in ('', 'cd /d/x && '))


def test_idiom_table_covers_every_pattern():
    assert _FOUND
    assert set(_FOUND) == set(_CMDS)
    assert {k[0] for k in _FOUND} == {'plan_review', 'fix_plan_review', 'prep', 'smoke', 'full', 'tier2',
                                       'finish', 'dbg_fix_verify', 'dbg_rerun_stale', 'dbg_promote_commit'}
    assert len(_FOUND) >= 27


@pytest.mark.parametrize('key', sorted(_CMDS), ids=lambda k: f'{k[0]}-{k[1]}')
def test_idiom_pattern_detects_plain_prefixed_and_not_echo(key):
    rx, cmd = _FOUND[key], _CMDS[key]
    assert _search(rx, cmd)
    assert _prefixed_ok(rx, cmd)
    assert not _search(rx, 'echo "%s"' % cmd)
    assert not _search(rx, "echo '%s'" % cmd)


def test_prefixed_check_is_not_vacuous():
    key = ('smoke', 0)
    rx = _FOUND[key]
    assert _NEW in rx
    assert _prefixed_ok(rx, _CMDS[key])
    assert not _prefixed_ok(rx.replace(_NEW, _OLD), _CMDS[key])
