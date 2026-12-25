# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Verify flow.json anchors/hashes against the LAIATH md files it was derived from.

flow_verify.py [--laiath D] [--flow F] [--write-hashes]
exit 0 ok, 3 drift (prints `MISSING-FILE <file>` once per absent file / `MISSING-ANCHOR <file>: <quote>` / `CHANGED <file>`).
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWN = HERE.parents[3]  # the LAIATH tree this flow.json ships in
SOURCES = ['CLAUDE.md', 'AGENTS.md', '.laiath/workflow.md'] + [
    f'.claude/agents/{n}.md' for n in ('scope', 'plan', 'implement', 'check', 'debug', 'red-team', 'research', 'runner',
                                       'kernel-perf-optimization')]


def norm(s):
    return ' '.join(s.split())


def _read(root, rel):
    try:
        # LF as committed: a Windows autocrlf checkout must hash to the same sources / git blob ids as Linux
        return (Path(root) / rel).read_bytes().replace(b'\r\n', b'\n')
    except OSError:
        return None


def iter_anchors(flow):
    for item in list(flow.get('nodes', [])) + list(flow.get('edges', [])):
        for a in item.get('anchors') or []:
            yield a


def verify(flow, laiath):
    """Return a list of drift lines (empty when ok)."""
    out = []
    texts = {}
    absent = set()
    for a in iter_anchors(flow):
        f = a['file']
        if f not in texts:
            raw = _read(laiath, f)
            texts[f] = None if raw is None else norm(raw.decode('utf-8', 'replace'))
        if texts[f] is None:
            if f not in absent:
                absent.add(f)
                out.append(f'MISSING-FILE {f}')
        elif norm(a['quote']) not in texts[f]:
            out.append(f"MISSING-ANCHOR {f}: {a['quote']}")
    for f, h in (flow.get('sources') or {}).items():
        raw = _read(laiath, f)
        if raw is None and f in absent:
            continue
        if raw is None or hashlib.sha256(raw).hexdigest() != h:
            out.append(f'CHANGED {f}')
    return out


def _same(a, b):
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return False


def git_blob(raw):
    """Git blob id of `raw` (sha1 of the blob header + content), computed without git."""
    return hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest()


def _git(root, *args):
    """Return (returncode, stdout) of `git -C root args`, or None when git is absent or times out."""
    try:
        r = subprocess.run(['git', '-C', str(root)] + list(args), capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.returncode, r.stdout


def _drift_files(drift):
    out = []
    for ln in drift:
        kind, _, rest = ln.partition(' ')
        f = rest.split(': ', 1)[0] if kind == 'MISSING-ANCHOR' else rest
        if kind in ('CHANGED', 'MISSING-FILE', 'MISSING-ANCHOR') and f not in out:
            out.append(f)
    return out


_DIRECTION = {}


def _head_key(root):
    try:
        import collect
        return collect.git_head(root)
    except Exception:
        return None


def _file_direction(root, f, blob, shallow):
    """'flow-behind' | 'tree-behind' | the undecided reason for one drifting file."""
    if not blob:
        return 'no-blobs'
    have = _git(root, 'cat-file', '-e', blob + '^{blob}')
    if have is None:
        return 'no-git'
    if have[0] != 0:
        return 'shallow' if shallow else 'tree-behind'
    r = _git(root, 'log', '-1', '--format=%H', f'--find-object={blob}', 'HEAD', '--', f)
    if r is None or r[0] != 0:
        return 'no-git'
    if r[1].strip():
        return 'flow-behind'
    return 'shallow' if shallow else 'tree-behind'


def direction(flow, root, files):
    """Which side is older when `files` of `root` differ from flow.json: (kind, basis).

    Uses the git blob ids flow.json recorded at sync (`source_blobs`): a recorded blob reachable from root's HEAD means
    the file moved on after the sync (flow.json is behind: 'stale'); a blob that root never had means root is older or
    diverged ('skew'). Anything git cannot decide is ('undecided', reason).
    """
    key = (str(root), _head_key(root),
           tuple((f, hashlib.sha256(raw).hexdigest() if (raw := _read(root, f)) is not None else None) for f in files))
    if None not in key and key in _DIRECTION:
        return _DIRECTION[key]
    blobs = flow.get('source_blobs') or {}
    res = None
    r = _git(root, 'rev-parse', '--is-shallow-repository')
    if r is None or r[0] != 0:
        res = ('undecided', 'no-git')
    else:
        shallow = r[1].strip() == 'true'
        kinds = []
        for f in files:
            k = _file_direction(root, f, blobs.get(f), shallow)
            kinds.append(k)
            if k == 'no-git':
                break
        if kinds and all(k == 'flow-behind' for k in kinds):
            res = ('stale', 'git')
        elif kinds and all(k == 'tree-behind' for k in kinds):
            res = ('skew', 'git')
        elif 'flow-behind' in kinds and 'tree-behind' in kinds:
            res = ('undecided', 'mixed')
        else:
            res = ('undecided', next((k for k in kinds if k not in ('flow-behind', 'tree-behind')), 'no-blobs'))
    _DIRECTION[key] = res
    return res


def assess(flow, laiath, own=None):
    """Classify the drift of `flow` against the monitored checkout `laiath`.

    flow.json is synced to the workflow files of the tree it ships in (`own`, default the monitor's own LAIATH
    root, OWN); the monitored checkout may run another workflow version (external: monitor from main, any branch under
    test). Returns dict(kind, severity, drift, nodes, basis):
      kind None        -- the model matches the monitored checkout (basis None);
      kind 'skew'      -- it matches its own tree (basis 'own-match') or that has no workflow files (e.g. a sparse
                          checkout, 'no-own-files'), or git history shows that tree is older than the model ('git'): the
                          monitored checkout runs another workflow version. Warn when an anchor/file is missing there
                          (`nodes` = node/edge ids whose rule may not apply to it), info when only file hashes differ;
      kind 'stale'     -- it differs from its own tree's files and git history shows flow.json is behind them
                          (basis 'git'): re-sync;
      kind 'undecided' -- it differs from its own tree's files and the direction is unknown (basis 'mixed', 'no-blobs',
                          'no-git' or 'shallow'): neutral, no remedy.
    """
    own = OWN if own is None else own
    drift = verify(flow, laiath)
    if not drift:
        return dict(kind=None, severity=None, drift=[], nodes=[], basis=None)
    if _same(own, laiath):
        own_drift = drift
    elif any((Path(own) / f).is_file() for f in SOURCES):
        own_drift = verify(flow, own)
    else:
        own_drift = None
    gone = {ln.split(' ', 1)[1] for ln in drift if ln.startswith('MISSING-FILE ')}
    quotes = {ln.split(' ', 1)[1] for ln in drift if ln.startswith('MISSING-ANCHOR ')}
    nodes = []
    for item in list(flow.get('nodes', [])) + list(flow.get('edges', [])):
        iid = item.get('id') or f"{item.get('from')}->{item.get('to')}"
        if any(a['file'] in gone or f"{a['file']}: {a['quote']}" in quotes for a in item.get('anchors') or []):
            nodes.append(iid)
    if own_drift is None:
        kind, basis = 'skew', 'no-own-files'
    elif not own_drift:
        kind, basis = 'skew', 'own-match'
    else:
        kind, basis = direction(flow, own, _drift_files(own_drift))
    return dict(kind=kind, severity='warn' if kind == 'stale' or nodes else 'info', drift=drift, nodes=nodes,
                basis=basis)


def write_hashes(flow, laiath):
    files = list(SOURCES) + [a['file'] for a in iter_anchors(flow) if a['file'] not in SOURCES]
    raws = {f: raw for f in files if (raw := _read(laiath, f)) is not None}
    flow['sources'] = {f: hashlib.sha256(raw).hexdigest() for f, raw in raws.items()}
    flow['source_blobs'] = {f: git_blob(raw) for f, raw in raws.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--laiath', default=str(HERE.parents[3]))
    ap.add_argument('--flow', default=str(HERE / 'flow.json'))
    ap.add_argument('--write-hashes', action='store_true')
    a = ap.parse_args(argv)
    flow = json.loads(Path(a.flow).read_text(encoding='utf-8'))
    if a.write_hashes:
        write_hashes(flow, a.laiath)
        Path(a.flow).write_text(json.dumps(flow, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    drift = verify(flow, a.laiath)
    for line in drift:
        print(line)
    return 3 if drift else 0


if __name__ == '__main__':
    sys.exit(main())
