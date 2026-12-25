"""Regenerate the sanitized session-chain fixtures (read-only on the sources).

    python sanitize.py <claude-projects-dir> [<out-dir>]

<claude-projects-dir> holds G--laiath-LAIATH-3 and G--laiath-LAIATH-2 (real
Claude Code projects). Only structural keys survive; every text/content/
thinking/input string is dropped or becomes "x". uuids and session ids are
kept verbatim (they are the link keys). See README.md.
"""
import json
import sys
from pathlib import Path

KEEP = ('type', 'subtype', 'uuid', 'parentUuid', 'logicalParentUuid', 'sessionId',
        'cwd', 'timestamp', 'continuedInSessionId', 'isSidechain', 'agentId')
KEEP_MSG = ('id', 'role', 'model', 'usage')
TEXT_KEYS = ('content', 'text', 'thinking', 'input')
MAX_BYTES = 200_000
P3, P2 = 'G--laiath-LAIATH-3', 'G--laiath-LAIATH-2'
OTHER_CWD = r'G:\other\proj'


def clean(rec, cwd=None):
    out = {k: rec[k] for k in KEEP if k in rec}
    m = rec.get('message')
    if isinstance(m, dict):
        out['message'] = {k: m[k] for k in KEEP_MSG if k in m}
    for k in TEXT_KEYS:
        if k in rec:
            out[k] = 'x'
    if cwd and 'cwd' in out:
        out['cwd'] = cwd
    return out


def records(path):
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            yield json.loads(line)
        except ValueError:
            continue


def cut(src, head=8, continued_to=None, first_boundary_only=False, cwd=None, no_continued=False):
    """Structural records: first `head`, first user/assistant, compact_boundary
    (+ the record its logicalParentUuid names), continued-in (optionally only
    those naming `continued_to`)."""
    recs = list(records(src))
    bounds = [r for r in recs if r.get('subtype') == 'compact_boundary']
    if first_boundary_only:
        bounds = bounds[:1]
    bids = {id(b) for b in bounds}
    parents = {b.get('logicalParentUuid') for b in bounds}
    out, seen_ua = [], False
    for i, r in enumerate(recs):
        t = r.get('type')
        keep = i < head or id(r) in bids or r.get('uuid') in parents
        if t == 'continued-in':
            keep = not no_continued and str(r.get('continuedInSessionId', '')).startswith(continued_to or '')
        if t in ('user', 'assistant') and not seen_ua:
            seen_ua = keep = True
        if keep:
            out.append(clean(r, cwd))
    return out


def write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = '\n'.join(json.dumps(r, separators=(',', ':')) for r in recs) + '\n'
    assert len(data.encode()) < MAX_BYTES, path
    path.write_text(data, encoding='utf-8')


def stem(pdir, prefix):
    hits = sorted(Path(pdir).glob(prefix + '*.jsonl'))
    assert hits, (pdir, prefix)
    return hits[0]


def main(argv):
    root = Path(argv[1])
    out = Path(argv[2]) if len(argv) > 2 else Path(__file__).resolve().parent
    # (set, project, prefix, cut kwargs)
    plan = [
        ('positive_ca56', P3, '845c820b', {}),
        ('positive_ca56', P3, 'ca56262d', {}),
        ('positive_ae8c', P2, 'ae8c47de', {}),
        ('positive_ae8c', P2, '8e60c1ab', {}),
        ('negative_resume', P3, '6cd58f45', {'head': 12}),
        ('negative_resume', P3, '845c820b', {'head': 12, 'first_boundary_only': True, 'no_continued': True}),
        ('negative_clear', P2, '09b2daea', {}),
        ('negative_clear', P2, '381224c9', {}),
        ('negative_title_only', P3, '66342329', {}),
        ('negative_title_only', P3, '3542c715', {}),
        ('negative_other_cwd', P3, '845c820b', {}),
        ('negative_other_cwd', P3, 'ca56262d', {'cwd': OTHER_CWD}),
        ('missing_target', P3, '18f6091e', {'continued_to': '855ce5ba'}),
    ]
    for sub, proj, prefix, kw in plan:
        src = stem(root / proj, prefix)
        write(out / sub / src.name, cut(src, **kw))
    # RT-20: the same subagent file under both 845c820b and ca56262d.
    for prefix in ('845c820b', 'ca56262d'):
        sdir = stem(root / P3, prefix).with_suffix('') / 'subagents'
        name = 'agent-abbcd2bdd2f3ae7fe'
        base = out / 'positive_ca56' / sdir.parent.name / 'subagents'
        write(base / (name + '.jsonl'), cut(sdir / (name + '.jsonl'), head=12))
        meta = json.loads((sdir / (name + '.meta.json')).read_text(encoding='utf-8'))
        meta = {k: ('x' if k in ('description', 'prompt') else v) for k, v in meta.items()}
        (base / (name + '.meta.json')).write_text(json.dumps(meta, separators=(',', ':')), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv)
