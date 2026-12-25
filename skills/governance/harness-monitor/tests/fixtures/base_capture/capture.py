"""Regenerate base_run.json / base_text.json from the current hra_lib / collect (run at the base code, C-BASE).

    python capture.py        # writes next to this file
Tests import `serialize_run`, `capture_run`, `capture_text` so both sides use one encoding.
"""
import collections
import dataclasses
import datetime
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
MON = TESTS.parent / 'scripts'
HRA = TESTS.parents[2] / 'harness-run-analysis' / 'scripts'
NOW = 1_800_000_000.0
CHAIN_CUT = TESTS / 'fixtures' / 'chain' / 'positive_ca56'
CA56 = 'ca56262d-6fdb-40b6-8d0b-1fc406f2fe56'
for p in (str(MON), str(HRA)):
    if p not in sys.path:
        sys.path.append(p)
import collect  # noqa: E402
import hra_lib  # noqa: E402


def _mf():
    spec = importlib.util.spec_from_file_location('make_fixture', TESTS / 'fixtures' / 'make_fixture.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _enc(v):
    if isinstance(v, collections.Counter):
        return {k: _enc(x) for k, x in sorted(v.items())}
    if isinstance(v, dict):
        return {str(k): _enc(x) for k, x in v.items()}
    if isinstance(v, (set, frozenset)):
        return sorted(_enc(x) for x in v)
    if isinstance(v, (list, tuple)):
        return [_enc(x) for x in v]
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat()
    if isinstance(v, Path):
        return v.as_posix()
    return v


def serialize_run(run):
    """Every Agent field, every Req, events, t0, t_end (json-ready; same encoding on both sides)."""
    return _enc({
        'agents': {aid: {f.name: getattr(a, f.name) for f in dataclasses.fields(a)}
                   for aid, a in sorted(run.agents.items())},
        'reqs': [dataclasses.asdict(r) for r in run.reqs],
        'events': run.events,
        't0': run.t0,
        't_end': run.t_end,
    })


def layouts(tmp):
    """name -> layout dict: the make_fixture 'debugging' build and the sanitized ca56262d cut (single transcript)."""
    mf = _mf()
    tmp = Path(tmp)
    paths = mf.build(tmp / 'mf', 'debugging', NOW)
    main = Path(paths['main'])
    ev = tmp / 'events_extra.jsonl'
    extra = [{'event': e, 'attributes': {'event.timestamp': '2027-01-15T07:05:00.000Z', 'tool_use_id': tid,
                                         'tool_name': 'Bash'}}
             for e in ('tool_decision', 'tool_result') for tid in ('adbg1_t0', 'no_such_tool_use')]
    extra.append({'event': 'subagent_completed', 'attributes': {'tool_use_id': 'adbg1_t0'}})
    ev.write_text(Path(paths['events']).read_text(encoding='utf-8') + ''.join(json.dumps(x) + chr(10) for x in extra),
                  encoding='utf-8', newline=chr(10))
    return {
        'make_fixture_events': dict(main_jsonl=paths['main'], subagent_dir=main.parent / mf.SID / 'subagents',
                                    events=ev),
        'make_fixture_debugging': dict(main_jsonl=paths['main'], subagent_dir=main.parent / mf.SID / 'subagents',
                                       events=paths['events']),
        'ca56262d_cut': dict(main_jsonl=CHAIN_CUT / f'{CA56}.jsonl', subagent_dir=CHAIN_CUT / CA56 / 'subagents'),
    }


def transcripts(tmp):
    """name -> transcript path for the text readers: texts.jsonl, each layout's main and subagent transcripts."""
    out = {'texts.jsonl': HERE / 'texts.jsonl'}
    for name, lay in layouts(tmp).items():
        out[f'{name}/MAIN'] = Path(lay['main_jsonl'])
        for f in sorted(Path(lay['subagent_dir']).glob('agent-*.jsonl')):
            out[f'{name}/{f.stem}'] = f
    return out


def capture_run(tmp):
    return {name: serialize_run(hra_lib.load_run(lay)) for name, lay in layouts(tmp).items()}


def capture_text(tmp):
    res = {}
    for name, p in transcripts(tmp).items():
        ts = []
        for line in p.read_text(encoding='utf-8').splitlines():
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get('type') == 'assistant' and d.get('timestamp'):
                t = collect._its(d['timestamp'])
                if t is not None:
                    ts.append(t)
        ts = sorted(set(ts))
        probes = ts + [(ts[-1] if ts else 0.0) + 1.0]
        res[name] = {'last_text': collect.last_text(p),
                     'text_before': [[t, collect.text_before(p, t)] for t in probes]}
    return res


def dump(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + '\n'


def main():
    with tempfile.TemporaryDirectory() as tmp:
        (HERE / 'base_run.json').write_bytes(dump(capture_run(tmp)).encode('utf-8'))
        (HERE / 'base_text.json').write_bytes(dump(capture_text(tmp)).encode('utf-8'))


if __name__ == '__main__':
    main()
