# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L26: per-message usage in hra_lib and the monitor price table."""
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT.parent / 'harness-run-analysis' / 'scripts'))
import hra_lib  # noqa: E402
import pricing  # noqa: E402


def test_family_matrix():
    for m, fam in (('claude-opus-5-5', 'opus'), ('claude-sonnet-5-5', 'sonnet'), ('claude-haiku-5-5', 'haiku')):
        assert pricing.family(m) == fam
        assert pricing.est_cost(m, 1000, 1000, 0, 0, 0) > 0
    for m in ('claude-fable-5-1', None, '<synthetic>'):
        assert pricing.family(m) is None
        assert pricing.est_cost(m, 10, 0, 0, 0, 0) is None
    assert pricing.est_cost('<synthetic>', 0, 0, 0, 0, 0) == 0.0


def test_exact_usd_and_1h_double():
    # opus (5, 25): 1e6*5 + 2e6*0.5 + 1e6*6.25 + 1e6*10 + 1e6*25 = 47.25
    assert abs(pricing.est_cost('claude-opus-5-5', 1_000_000, 1_000_000, 2_000_000, 1_000_000, 1_000_000) - 47.25) < 1e-9
    assert abs(pricing.est_cost('claude-opus-5-5', 0, 0, 0, 0, 1_000_000)
               - 2 * pricing.est_cost('claude-opus-5-5', 0, 0, 0, 1_000_000, 0) * 1.0 / 1.25) < 1e-9


def test_env_override(monkeypatch):
    base = dict(pricing.PRICING)
    try:
        monkeypatch.setenv('HAX_PRICING', json.dumps({'Opus': [10, 50]}))
        importlib.reload(pricing)
        assert pricing.PRICING['opus'] == (10.0, 50.0)
        assert pricing.PRICING['sonnet'] == base['sonnet']
        monkeypatch.setenv('HAX_PRICING', '{bad')
        importlib.reload(pricing)
        assert pricing.PRICING['opus'] == base['opus']
    finally:
        monkeypatch.delenv('HAX_PRICING', raising=False)
        importlib.reload(pricing)


def _line(mid, ts, out, model='claude-opus-5-5', **extra):
    u = {'input_tokens': 5, 'output_tokens': out, 'cache_read_input_tokens': 7, 'cache_creation_input_tokens': 9}
    u.update(extra)
    return json.dumps({'type': 'assistant', 'timestamp': ts,
                       'message': {'id': mid, 'model': model, 'usage': u, 'content': []}})


def test_agent_usage_per_mid_max(tmp_path):
    p = tmp_path / 'a.jsonl'
    cc = {'cache_creation': {'ephemeral_5m_input_tokens': 4, 'ephemeral_1h_input_tokens': 5}}
    p.write_text('\n'.join([_line('m1', '2026-01-01T00:00:02Z', 10),
                            _line('m1', '2026-01-01T00:00:01Z', 20, **cc),
                            _line('m1', '2026-01-01T00:00:03Z', 30, **cc),
                            _line('m2', '2026-01-01T00:00:05Z', 3, model='claude-haiku-5-5')]) + '\n', encoding='utf-8')
    ag = hra_lib._load_agent('A', p, {})
    assert set(ag.usage) == {'m1', 'm2'}
    t, model, inp, out, cr, cc5, cc1h = ag.usage['m1']
    assert (model, inp, out, cr, cc5, cc1h) == ('claude-opus-5-5', 5, 30, 7, 9, 5)
    assert t == hra_lib._ts('2026-01-01T00:00:01Z')
    assert ag.usage['m2'][1:] == ('claude-haiku-5-5', 5, 3, 7, 9, 0)
