#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Digest a kernel_optimizer run (workflow/.runs/<run_id>/ or an archive of one) for lesson mining.

usage: run_digest.py <run_dir | runs_parent_dir | archive (.7z/.zip/.tar*)> [--run NAME] [--node N]
                     [--full] [--with-scratch]

An archive or parent dir may hold several runs: then a cross-run summary is printed first
(one line per run + every node's pattern/result, grouped by run), followed by the per-run
digest of each run (or only --run NAME). Inventory lists per-agent start, duration, tool calls and
infra flags (interrupted / API errors). Archives are extracted WITHOUT scratch/ and ult/
(often GBs of build products) unless --with-scratch is given.

Prints (markdown):
  1. node table: id, parent, type, status, accepted, speedup_over_base, optimized_ms,
     roofline_pct, direction_class, pattern name, pattern source/skill_path
  2. tree / sibling groups (same parent) -- compare accepted vs rejected siblings first
  3. red flags: impossible roofline (>100%), correctness failures, loop-backs, base rechecks,
     tooling failures recorded in verify.checks / hw_profile notes
  4. per node: design rationale, delta_relative_to_base, prior_attempts_considered, verify
     reading / sweep summary (truncated unless --full)
  5. inventory: trace steps, agent transcripts (agent id -> role, #lines), report.html
Archives are extracted to a temp dir under the checkout's temp root, never the system temp
(7z / unzip / tar must be installed).
"""
import glob, json, os, re, shutil, subprocess, sys, tempfile


def _tmp_root():
    """Temp root, never the system temp dir (SDL): <LAIATH checkout>/.laiath/tmp/run when this file sits in a LAIATH
    checkout, else <kernel_optimizer checkout>/.tmp/run (a copy outside both: .tmp/run next to this file)."""
    here = d = os.path.dirname(os.path.abspath(__file__))
    ko = None
    while True:
        if os.path.isfile(os.path.join(d, '.laiath', 'scripts', 'laiath_tmp.py')):
            base = os.path.join(d, '.laiath', 'tmp', 'run')
            break
        if ko is None and os.path.isfile(os.path.join(d, 'workflow', 'kernel_optimizer.workflow.js')):
            ko = d
        if os.path.dirname(d) == d:
            base = os.path.join(ko or here, '.tmp', 'run')
            break
        d = os.path.dirname(d)
    os.makedirs(base, exist_ok=True)
    return base


def extract(path, with_scratch=False):
    """Return (list of run dirs, temp dir or None)."""
    tmp = None
    if not os.path.isdir(path):
        tmp = tempfile.mkdtemp(prefix='run_digest_', dir=_tmp_root())
        if path.endswith('.7z'):
            cmd = ['7z', 'x', '-y', f'-o{tmp}', path]
            if not with_scratch:
                cmd += ['-xr!scratch', '-xr!ult']
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        elif path.endswith('.zip'):
            cmd = ['unzip', '-q', path, '-d', tmp]
            if not with_scratch:
                cmd += ['-x', '*/scratch/*', '*/ult/*']
            subprocess.run(cmd, check=True)
        else:
            cmd = ['tar', 'xf', path, '-C', tmp]
            if not with_scratch:
                cmd += ['--exclude=scratch', '--exclude=ult']
            subprocess.run(cmd, check=True)
        path = tmp
    runs = []
    for root, dirs, _ in os.walk(path):
        if os.path.isdir(os.path.join(root, 'memory', 'nodes')):
            runs.append(root)
            dirs[:] = []  # do not descend into a run
        elif os.path.basename(root) in ('scratch', 'ult', 'agent_transcripts', 'trace'):
            dirs[:] = []
    if not runs:
        sys.exit(f'no memory/nodes/ found under {path}')
    return sorted(runs), tmp

def load_nodes(run):
    nodes = {}
    for f in glob.glob(os.path.join(run, 'memory', 'nodes', '*.json')):
        try:
            d = json.load(open(f))
            nodes[d['node_id']] = d
        except Exception as e:
            print(f'(skip {f}: {e})')
    return nodes

def g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d

def short(x, n):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    s = re.sub(r'\s+', ' ', s or '')
    return s if n <= 0 or len(s) <= n else s[:n] + ' ...'

def main():
    argv = sys.argv[1:]
    opt = lambda k: argv[argv.index(k) + 1] if k in argv else None
    full, with_scratch = '--full' in argv, '--with-scratch' in argv
    only = int(opt('--node')) if opt('--node') is not None else None
    want = opt('--run')
    vals = {opt('--node'), want}
    pos = [a for a in argv if not a.startswith('--') and a not in vals]
    if not pos:
        sys.exit(__doc__)
    runs, tmp = extract(pos[0], with_scratch)
    if want:
        runs = [r for r in runs if os.path.basename(os.path.normpath(r)) == want] or sys.exit(f'no run {want}')
    if len(runs) > 1:
        print(f'# Cross-run summary ({len(runs)} runs)\n')
        print('| run | nodes | accepted chain | best x_orig | best ms | best roofline% |')
        print('|---|---|---|---|---|---|')
        allrows = []
        for r in runs:
            ns = load_nodes(r)
            acc = [i for i in sorted(ns) if g(ns[i], 'verify', 'accepted')]
            best = min((ns[i] for i in acc if isinstance(g(ns[i], 'verify', 'perf', 'optimized_ms'), (int, float))),
                       key=lambda d: g(d, 'verify', 'perf', 'optimized_ms'), default=None)
            bp = g(best, 'verify', 'perf') or {}
            print(f"| {os.path.basename(os.path.normpath(r))} | {len(ns)} | {acc} | "
                  f"{short(bp.get('speedup_over_original_baseline'), 8)} | {short(bp.get('optimized_ms'), 9)} | "
                  f"{short(bp.get('roofline_pct'), 6)} |")
            for i in sorted(ns):
                d = ns[i]
                allrows.append((os.path.basename(os.path.normpath(r)), i, d.get('parent_id'),
                                g(d, 'verify', 'accepted'), g(d, 'verify', 'perf', 'speedup_over_base'),
                                g(d, 'design', 'pattern', 'name') or ''))
        print('\n## All attempts across runs (same idea in several runs = candidate rule)\n')
        print('Rows identical to an earlier run (same node id, parent, pattern, result) are marked')
        print('`= <run>`: resumed/copied lineage, NOT an independent reproduction.\n')
        print('| run | node | parent | acc | x_base | pattern | lineage |')
        print('|---|---|---|---|---|---|---|')
        seen = {}
        for row in allrows:
            key = (row[1], row[2], row[3], short(row[4], 12), row[5])
            dup = seen.get(key)
            if dup is None and row[5] != 'original_baseline':
                seen[key] = row[0]
            print(f'| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {short(row[4], 8)} | {short(row[5], 110)} | '
                  f"{'= ' + dup if dup else ''} |")
        print()
    for run in runs:
        digest(run, full, only)
    if tmp:
        print(f'\n(extracted to {tmp}; delete when done: rm -rf {tmp})')

def digest(run, full, only):
    T = 0 if full else 400
    nodes = load_nodes(run)
    print(f'# Run digest: {os.path.basename(os.path.normpath(run))}  ({len(nodes)} nodes)\n')

    print('## Nodes\n')
    print('| id | parent | type | status | acc | x_base | ms | roofline% | class | pattern | source |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for i in sorted(nodes):
        d = nodes[i]
        v, ds = d.get('verify') or {}, d.get('design') or {}
        p = v.get('perf') or {}
        src = g(ds, 'pattern', 'skill_path') or g(ds, 'pattern', 'source') or ''
        src = src.replace('skills/kernel/kernel-developing/', '')
        print(f"| {i} | {d.get('parent_id')} | {d.get('node_type')} | {d.get('status')} | {v.get('accepted')} | "
              f"{short(p.get('speedup_over_base'), 8)} | {short(p.get('optimized_ms'), 9)} | "
              f"{short(p.get('roofline_pct'), 6)} | {ds.get('direction_class', '')} | "
              f"{short(g(ds, 'pattern', 'name') or '', 80)} | {short(src, 60)} |")

    print('\n## Sibling groups (same parent: compare accepted vs rejected here, not vs root)\n')
    kids = {}
    for i, d in nodes.items():
        kids.setdefault(d.get('parent_id'), []).append(i)
    for par, ch in sorted(kids.items(), key=lambda x: (x[0] is None, x[0])):
        if len(ch) > 1:
            desc = ', '.join(f"{c}({'acc' if g(nodes[c], 'verify', 'accepted') else nodes[c].get('status')})" for c in sorted(ch))
            print(f'- parent {par}: {desc}')
    chain = [i for i in sorted(nodes) if g(nodes[i], 'verify', 'accepted')]
    print(f'- accepted nodes: {chain}')

    print('\n## Branches and plateaus (local-optimum check)\n')
    ms = lambda i: g(nodes[i], 'verify', 'perf', 'optimized_ms')
    def subtree(i):  # visited set: runs can hold self-parented / cyclic node files
        out, st, seen = [], [i], set()
        while st:
            k = st.pop()
            if k in seen:
                continue
            seen.add(k); out.append(k); st += kids.get(k, [])
        return out
    for par, ch in sorted(kids.items(), key=lambda x: (x[0] is None, x[0])):
        if par is None or len(ch) < 2:
            continue
        parts = []
        for c in sorted(ch):
            sub = [k for k in subtree(c) if g(nodes[k], 'verify', 'accepted') and isinstance(ms(k), (int, float))]
            best = min(sub, key=ms) if sub else None
            parts.append(f"branch {c}: {len(subtree(c))} nodes, best " + (f"node {best} {ms(best)}" if best is not None else "none accepted"))
        print(f'- fork at {par}: ' + ' | '.join(parts))
    for i in sorted(nodes):
        ch = kids.get(i, [])
        if ch and g(nodes[i], 'verify', 'accepted') and not any(g(nodes[c], 'verify', 'accepted') for c in ch):
            print(f'- plateau at node {i}: all {len(ch)} children rejected/unverified {sorted(ch)} '
                  f'-> "no gain from base {i}", not "no gain"')
    for i in sorted(nodes):
        if g(nodes[i], 'verify', 'accepted') and not kids.get(i) and i not in (max(nodes),):
            print(f'- leaf accepted node {i} never extended (unexplored, not worse)')

    print('\n## Red flags\n')
    for i in sorted(nodes):
        d, flags = nodes[i], []
        v = d.get('verify') or {}
        rp = g(v, 'perf', 'roofline_pct')
        if isinstance(rp, (int, float)) and rp > 100:
            flags.append(f'roofline_pct={rp:.0f}% > 100 (impossible: measurement/queue/caching bug?)')
        if g(v, 'correctness', 'checked') and not g(v, 'correctness', 'passed'):
            flags.append('correctness FAILED')
        if d.get('parent_id') == i:
            flags.append('parent_id == node_id (self-parented node file)')
        if d.get('design') and not d.get('verify'):
            flags.append('no verify: impl build failed (0-cost)' if g(d, 'impl', 'build_status') == 'build_failed'
                         else 'no verify: crashed / unmeasured stub (not a negative result; re-issued later?)')
        if d.get('status') not in (None, 'verified'):
            flags.append(f"status={d.get('status')}")
        if g(v, 'loop_back', 'requested'):
            flags.append(f"loop_back -> {g(v, 'loop_back', 'target')}: {short(g(v, 'loop_back', 'reason'), 160)}")
        if g(v, 'base_recheck', 'ran'):
            flags.append('base_recheck ran')
        for k, val in (v.get('checks') or {}).items():
            if re.search(r'\bFAIL', str(val)):
                flags.append(f'check {k}: {short(val, 160)}')
        if flags:
            print(f'- node {i}: ' + ' | '.join(flags))

    print('\n## Per-node detail\n')
    for i in sorted(nodes):
        if only is not None and i != only:
            continue
        d = nodes[i]
        ds, im, v = d.get('design') or {}, d.get('impl') or {}, d.get('verify') or {}
        print(f"### node {i} (parent {d.get('parent_id')}, {d.get('node_type')}, accepted={v.get('accepted')})")
        for label, val in [
            ('pattern', g(ds, 'pattern', 'name')),
            ('rationale', g(ds, 'pattern', 'rationale')),
            ('bottleneck_summary', g(ds, 'profiling_summary', 'bottleneck_summary')),
            ('key_signals', g(ds, 'profiling_summary', 'key_signals')),
            ('delta_relative_to_base', ds.get('delta_relative_to_base')),
            ('prior_attempts_considered', ds.get('prior_attempts_considered')),
            ('tunable_params', [t.get('name') for t in ds.get('tunable_params') or [] if isinstance(t, dict)]),
            ('impl build', f"{im.get('build_status')} attempts={im.get('build_attempts')}"),
            ('impl notes', g(im, 'perf_self_measured', 'note')),
            ('impl sweep reading', g(im, 'sweep_results', 'reading')),
            ('impl grf_constraint', g(im, 'grf_constraint', 'finding')),
            ('verify sweep reading', g(v, 'sweep_summary', 'reading')),
            ('verify correctness note', g(v, 'correctness', 'note')),
            ('hw_profile asm notes', g(v, 'hw_profile', 'asm', 'notes')),
            ('hw_profile stalls_note', g(v, 'hw_profile', 'stalls_note')),
        ]:
            if val not in (None, '', [], {}):
                print(f'- **{label}**: {short(val, T)}')
        print()

    print('## Inventory\n')
    tr = sorted(glob.glob(os.path.join(run, 'trace', '*_*_*.json')),
                key=lambda p: int(re.match(r'(\d+)', os.path.basename(p)).group(1)) if re.match(r'\d+', os.path.basename(p)) else 0)
    steps = sorted({re.sub(r'_(input|output)\.json$', '', os.path.basename(p)) for p in tr},
                   key=lambda s: int(s.split('_')[0]) if s.split('_')[0].isdigit() else 0)
    print(f"- trace steps ({len(steps)}): {', '.join(steps)}")
    at = sorted(glob.glob(os.path.join(run, 'agent_transcripts', 'agent-*.jsonl')))
    print(f'- agent transcripts: {len(at)}' + ('' if at else ' (none -- run copy_agent_transcripts.sh, or rely on trace/ + nodes/)'))
    for p in at:
        role, n, ts, tools, flags = '?', 0, [], 0, set()
        with open(p, errors='replace') as fh:
            for line in fh:
                n += 1
                if role == '?':
                    m = re.search(r'You are the ([a-z_]+_agent)\.?\s*(STEP=\d+)?', line)
                    if m:
                        role = f'{m.group(1)} {m.group(2) or ""}'.strip()
                m = re.search(r'"timestamp":\s*"([0-9T:.\-]+)Z?"', line)
                if m:
                    ts.append(m.group(1)[:19])
                tools += line.count('"type": "tool_use"') + line.count('"type":"tool_use"')
                if 'Request interrupted by user' in line:
                    flags.add('ends "interrupted" (infra abort unless a human really pressed Esc -- check the timeline)')
                for e in re.findall(r'API Error: (?:Request rejected \()?(\d{3})', line):
                    flags.add(f'API error {e}')
        dur = ''
        if ts:
            import datetime as _dt
            a, b = (_dt.datetime.fromisoformat(min(ts)), _dt.datetime.fromisoformat(max(ts)))
            dur = f', {min(ts)} +{(b - a).total_seconds() / 60:.1f} min, {tools} tool calls'
        print(f'  - {os.path.basename(p)}: {role}, {n} lines{dur}' + ('' if not flags else ' | ' + '; '.join(sorted(flags))))
    for extra in ('report.html', 'memory/timing_convention.json', 'trace/roofline.json'):
        if os.path.exists(os.path.join(run, extra)):
            print(f'- {extra}')

if __name__ == '__main__':
    main()
