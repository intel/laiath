# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Artifacts & iterations: the pure collector logic (no git, no subprocess, no I/O beyond walking a given task dir).

Pieces (docs/harness/harness-monitor-artifacts.md, plan.md §A1-§A5):
  catalogue / CATALOGUE   the task-dir files the section lists, with owner stage and versioned flag
  provenance              who wrote each captured version (transcript write, known tool, unknown)
  rollup / badges         rework per stage: one round per writer act, credited to the file's owner stage
  parse_counts / pin_sha  patch +/- counts, code-gate pin S from `CHECK-MODE: review <sha>` prompts
  section                 the snapshot `artifacts` dict from the server's files/index.json
"""
import functools
import os
import re
from fnmatch import fnmatchcase

# (glob, owner flow node, versioned); first match wins. `**` only as a trailing `/**` (any file below the dir).
CATALOGUE = [
    ('prd.md', 'scope', True),
    ('scope/scope.json', 'scope', True),
    ('scope/*.md', 'scope', True),
    ('scope/machine-facts.json', 'scope', True),
    ('host-ready.json', 'precheck', True),
    ('platforms-input.json', 'precheck', True),
    ('intake.json', 'precheck', True),
    ('gguf-analysis.md', 'gguf', True),
    ('plan.md', 'plan', True),
    ('design-alignment.md', 'plan', True),
    ('wp/WP*.md', 'plan', True),
    ('validation-testset.yaml', 'plan', True),
    ('scenarios/**', 'plan', True),
    ('testset-redteam.md', 'plan_review', True),
    ('check-findings.md', 'code_review', True),
    ('wp/FIX*.md', 'code_review', True),
    ('debug-graph*.json', 'dbg_debug', True),
    ('kernel-debug-handoff.json', 'dbg_debug', True),
    ('testset-redteam-*.md', 'plan_review', True),
    ('testset-integrity.jsonl', 'plan_review', False),
    ('ra-results.json', 'plan_review', True),
    ('probe.json', 'precheck', True),
    ('infra.json', 'precheck', True),
    ('model-info.json', 'precheck', True),
    ('scope/reference-repos.json', 'scope', True),
    ('build-ult.md', 'build_ult', True),
    ('build-ult/**', 'build_ult', False),
    ('check-verdicts.jsonl', 'code_review', False),
    ('validation-runs.jsonl', 'smoke', False),
    ('repo-ult-runs.jsonl', 'result_review', False),
    ('validation-status.json', 'smoke', False),
    ('runs/*.log', 'smoke', False),
    # perf flow files (task dir only), owned by the perf lane nodes `perf_<step>` that perf_flow.lane draws
    ('perf-targets*', 'perf_basis', True),
    ('platform-derived.json', 'perf_basis', True),
    ('perf-hotspots-*.md', 'perf_profile', True),
    ('perf-rounds*', 'perf_verify', True),
    ('perf-reuse-ledger.md', 'perf_optimize', True),
]

# readable names of the perf lane owners, used when the artifacts flow carries no lane node for them
PERF_LABELS = {'perf_basis': 'Roofline basis', 'perf_profile': 'Profile', 'perf_verify': 'Verify',
               'perf_optimize': 'Tune kernels', 'result_review': 'Result gate'}
# never catalogued (bookkeeping / scratch): subtasks.json, liveness.json, task.json, *.bak, validation-keys.json,
# validation-pending-history.jsonl, harness-gaps*, runs/*-liveness.jsonl. The kernel_optimizer launch args
# (.laiath/tmp/<task>/) and the option-pipeline records (.laiath/.option-pipeline/) live outside the task dir: no
# catalogue glob can name them.

# tool script -> the task-dir file it writes (provenance step 2)
KNOWN_WRITERS = {'validation_status.py': 'validation-status.json', 'scope_validate.py': 'scope/scope.json',
                 'machine_facts.py': 'scope/machine-facts.json', 'host_ready.py': 'host-ready.json',
                 'platform_measure.py': 'platforms-input.json', 'model_intake.py': 'intake.json'}

# the flow nodes whose act may be credited for a file of that owner; any other writer node credits the owner
OWNER_NODES = {'plan': {'plan', 'fix_plan'}, 'plan_review': {'plan_review', 'fix_plan_review'},
               'code_review': {'code_review', 'dbg_code_gate', 'result_review'}, 'smoke': {'smoke', 'full', 'tier2', 'prep'},
               'scope': {'scope'}, 'gguf': {'gguf'}, 'dbg_debug': {'dbg_debug'}}
RUNS_NODES = ('build_ult', 'dbg_build_ult', 'prep', 'smoke', 'full', 'tier2')
FIRST_COMMIT_NODE = 'implement'
FIX_COMMIT_NODE = 'dbg_promote_commit'

_PIN_RE = re.compile(r'CHECK-MODE:\s*review\s+([0-9a-f]{7,40})')
_COMMIT_WINDOW_S = 300  # a `git commit` Bash call this close to the commit time names the author agent


def _glob_match(rel, glob):
    if glob.endswith('/**'):
        return rel.startswith(glob[:-2]) and len(rel) > len(glob) - 2
    rs, gs = rel.split('/'), glob.split('/')
    return len(rs) == len(gs) and all(fnmatchcase(r, g) for r, g in zip(rs, gs))


def _owner_of(rel):
    if '__pycache__' in rel.split('/') or rel.endswith(('.pyc', '.pyo')):
        return None  # compiled driver caches are not task artifacts
    for glob, owner, versioned in CATALOGUE:
        if _glob_match(rel, glob):
            return owner, versioned
    return None


def catalogue(task_dir):
    """[{rel, abs, versioned, owner}] for every catalogued file below task_dir, sorted by posix rel."""
    out = []
    if not task_dir or not os.path.isdir(str(task_dir)):
        return out
    root = str(task_dir)
    for dp, _dn, fns in os.walk(root):
        for fn in fns:
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, root).replace(os.sep, '/')
            hit = _owner_of(rel)
            if hit:
                out.append({'rel': rel, 'abs': p, 'versioned': hit[1], 'owner': hit[0]})
    out.sort(key=lambda r: r['rel'])
    return out


@functools.lru_cache(maxsize=16384)  # pure; provenance() normalises every write path once per artifact
def _norm(p):
    return os.path.normcase(str(p or '').replace('\\', '/'))


def _in_window(t, lo, hi):
    return t is not None and (lo is None or t > lo) and (hi is None or t <= hi)


def _act_for(act_index, aid, t):
    """(node, act_t, trigger) of the act of `aid` whose [t, t_end] holds time t, else None."""
    for node, a_id, a_t, a_end, trig in act_index:
        if a_id == aid and a_t is not None and a_t <= t <= (a_end if a_end is not None else a_t):
            return node, a_t, trig
    return None


def _writer(kind='unknown', node=None, agent_id=None, agent_type=None, subtask=None, edits=0, tool=None,
            act_t=None, trigger=None):
    return {'kind': kind, 'agent_id': agent_id, 'agent_type': agent_type, 'subtask': subtask, 'node': node,
            'edits': edits, 'tool': tool, 'act_t': act_t, 'trigger': trigger}


def provenance(rel, abs_path, task, owner, versions, writes, bashes, act_index):
    """One writer dict per version (docs §6, plan §A4). Window of version v = (previous captured_at, v.captured_at].
    writes [(t, file_path, agent_id, agent_type, subtask)], bashes [(t, command, agent_id, agent_type)],
    act_index [(node, aid, t, t_end, trigger)]."""
    suffix = _norm('/%s/%s' % (task, rel))
    want = _norm(abs_path) if abs_path else None
    mine = []
    for t, fp, aid, atype, subtask in writes:
        n = _norm(fp)
        if n == want or n.endswith(suffix):
            mine.append((t, aid, atype, subtask))
    tools = [name for name, target in KNOWN_WRITERS.items() if target == rel]
    out, lo = [], None
    for v in versions:
        hi = v.get('captured_at')
        hit = [m for m in mine if _in_window(m[0], lo, hi)]
        if hit:
            t, aid, atype, subtask = max(hit, key=lambda m: m[0])
            act = _act_for(act_index, aid, t)
            out.append(_writer('agent', act[0] if act else owner, aid, atype, subtask, len(hit),
                               None, act[1] if act else None, act[2] if act else None))
        else:
            tb = [b for b in bashes if _in_window(b[0], lo, hi) and any(tl in (b[1] or '') for tl in tools)] if tools else []
            if tb:
                t, cmd, aid, atype = max(tb, key=lambda b: b[0])
                tool = next(tl for tl in tools if tl in (cmd or ''))
                act = _act_for(act_index, aid, t)
                out.append(_writer('tool', act[0] if act else owner, aid, atype, None, 0, tool))
            else:
                out.append(_writer('unknown', owner))
        lo = hi if hi is not None else lo
    return out


def credit(file, version):
    """The flow node a version's round is credited to: the writer's node when it belongs to the file's owner stage
    (plan <-> fix_plan, code_review <-> dbg_code_gate / result_review, ...), else the owner."""
    owner = file.get('owner')
    node = ((version or {}).get('writer') or {}).get('node')
    return node if node in OWNER_NODES.get(owner, {owner}) else owner


def _round_key(file, version):
    w = (version or {}).get('writer') or {}
    if w.get('kind') == 'agent':
        return ('act', w.get('agent_id'), w.get('act_t'))
    return ('v', file.get('path'), version.get('rev'))


def _file_rounds(file):
    """[(credit node, round trigger label|None)] in rev order: one entry per distinct writer act (first version of the act)."""
    seen, rounds = set(), []
    for v in file.get('versions') or []:
        k = _round_key(file, v)
        if k in seen:
            continue
        seen.add(k)
        rounds.append((credit(file, v), (v.get('writer') or {}).get('trigger')))
    return rounds


def _commit_nodes(commits):
    return [c.get('node') or (FIRST_COMMIT_NODE if i == 0 else FIX_COMMIT_NODE) for i, c in enumerate(commits or [])]


def rollup(files, commits, act_counts, labels, triggers, wall):
    """Stage rows (plan §A5): files = §A3 file rows after provenance, commits = index commits, act_counts {node: n acts},
    labels {node: label}, triggers {node: [act trigger|None per act]} (runs-kind causes), wall {node: wall_s}.
    Returns [{node, label, rounds, rework, causes: [{label, count}], duration_s, files: [path], kind}] in `labels` order."""
    rework, first, causes, paths = {}, set(), {}, {}

    def lab(n):
        return labels.get(n) or PERF_LABELS.get(n) or n

    def cause(n, label):
        c = causes.setdefault(n, {})
        c[label or lab(n)] = c.get(label or lab(n), 0) + 1

    for f in files or []:
        if f.get('versioned') is False:
            for v in (f.get('versions') or [])[-1:]:
                paths.setdefault(credit(f, v), []).append(f['path'])
            continue
        rounds = _file_rounds(f)
        for n in {n for n, _ in rounds}:
            paths.setdefault(n, []).append(f['path'])
        for i, (n, trig) in enumerate(rounds):
            if i == 0:
                first.add(n)
            else:
                rework[n] = rework.get(n, 0) + 1
                cause(n, trig)
    for i, n in enumerate(_commit_nodes(commits)):
        if i == 0:
            first.add(n)
        else:
            rework[n] = rework.get(n, 0) + 1
            cause(n, None)
    stages = []
    nodes = list(labels)
    nodes += [n for n in list(paths) + list(rework) + list(first) + list(RUNS_NODES) if n not in nodes]
    for n in dict.fromkeys(nodes):
        acts = act_counts.get(n, 0) or 0
        if n in RUNS_NODES:
            if not acts and n not in paths:
                continue
            rc = {}
            for t in (triggers.get(n) or [])[1:acts]:
                rc[t or lab(n)] = rc.get(t or lab(n), 0) + 1
            missing = max(0, acts - 1) - sum(rc.values())
            if missing > 0:
                rc[lab(n)] = rc.get(lab(n), 0) + missing
            stages.append({'node': n, 'label': lab(n), 'rounds': acts, 'rework': max(0, acts - 1),
                           'causes': [{'label': k, 'count': c} for k, c in rc.items()],
                           'duration_s': wall.get(n, 0), 'files': sorted(paths.get(n, [])), 'kind': 'runs'})
            continue
        rw = rework.get(n, 0)
        rounds = rw + (1 if n in first else 0)
        if not rounds and n not in paths:
            continue
        stages.append({'node': n, 'label': lab(n), 'rounds': rounds, 'rework': rw,
                       'causes': [{'label': k, 'count': c} for k, c in causes.get(n, {}).items()],
                       'duration_s': wall.get(n, 0), 'files': sorted(paths.get(n, [])), 'kind': 'files'})
    return stages


def badges(stages, files, commits):
    """{node: (artifacts, rework)}: artifacts = files whose latest version is credited to the node + commits credited to it."""
    art = {}
    for f in files or []:
        vs = f.get('versions') or []
        if vs:
            n = credit(f, vs[-1])
            art[n] = art.get(n, 0) + 1
    for n in _commit_nodes(commits):
        art[n] = art.get(n, 0) + 1
    rw = {s['node']: s.get('rework', 0) for s in stages or []}
    return {n: (art.get(n, 0), rw.get(n, 0)) for n in list(dict.fromkeys(list(art) + list(rw)))}


def parse_counts(patch_text):
    """(added, deleted) of a unified diff / `git format-patch` text: only lines after the first `diff --git`, `+++` / `---`
    header lines ignored, everything from the format-patch signature line `-- ` on ignored."""
    added = deleted = 0
    started = False
    for line in (patch_text or '').splitlines():
        if not started:
            started = line.startswith('diff --git')
            continue
        if line == '-- ':
            break
        if line.startswith('+++') or line.startswith('---'):
            continue
        if line.startswith('+'):
            added += 1
        elif line.startswith('-'):
            deleted += 1
    return added, deleted


def pin_sha(check_prompts, commit_shas, head):
    """Code-gate pin S: the newest `CHECK-MODE: review <sha>` in `check_prompts` (oldest first) that is not HEAD and
    not a commit (a match is a commit when any full commit sha startswith it). None when there is none."""
    commit_shas = [c for c in (commit_shas or []) if c]
    for prompt in reversed([p for p in (check_prompts or []) if p]):
        for m in reversed(_PIN_RE.findall(prompt)):
            if head and (head.startswith(m) or m.startswith(head)):
                continue
            if any(c.startswith(m) for c in commit_shas):
                continue
            return m
    return None


def _href(stored):
    return 'files/' + stored if stored else None


def _author(bashes, t):
    """agent_type of the `git commit` Bash call nearest to commit time t (within _COMMIT_WINDOW_S), else None."""
    best = None
    for bt, cmd, _aid, atype in bashes:
        if bt is None or t is None or 'git commit' not in (cmd or ''):
            continue
        d = abs(bt - t)
        if d <= _COMMIT_WINDOW_S and (best is None or d < best[0]):
            best = (d, atype)
    return best[1] if best else None


def _diff_row(row):
    return {'added': row.get('added', 0), 'deleted': row.get('deleted', 0), 'href': _href(row.get('stored'))}


def _round_row(r):
    """One read-only row `perf-round-<n>` from a perf_view round row (n, metric, state, commit); no versions, no link."""
    bits = [str(r.get('metric') or '-'), str(r.get('state') or 'no run result')]
    if r.get('commit'):
        bits.append(str(r['commit'])[:8])
    return {'path': 'perf-round-%s' % r.get('n'), 'stage': 'perf_verify', 'owner': 'perf_verify', 'versioned': False,
            'versions': [], 'href_latest': None, 'href_ext': None, 'round': ' · '.join(bits)}


def _reuse_row(r):
    """One read-only row `perf-reuse-r<n>-<op>` from a perf_view round row carrying `reuse`; no versions, no link."""
    u = r['reuse']
    ko = ('KO %s' % u['budget'] if u.get('budget') else 'KO') if u.get('ko') else ('no KO' if u.get('ko') is False else None)
    bits = [x for x in (u.get('level'), ko, (u.get('reason') or '')[:80] or None, u.get('decision_id')) if x]
    return {'path': 'perf-reuse-r%s-%s' % (r.get('n'), u.get('op') or 'op'), 'stage': 'perf_optimize',
            'owner': 'perf_optimize', 'versioned': False, 'versions': [], 'href_latest': None, 'href_ext': None,
            'round': ' · '.join(bits)}


def section(src, index, writes, bashes, act_index, act_counts, labels, triggers, wall, extra_links=None, perf_rounds=None):
    """The snapshot `artifacts` dict (plan §A3) from the artifact_sources dict `src` and the server's files/index.json
    `index` (None / {} before the first capture). Without index['git']['available'] there are no commit, worktree, pin
    or build_diff rows and no warning (D6). `extra_links(kind, task, rel)` is an optional caller hook returning an extra
    link (str) or None: kind `file` (a catalogued file `rel` of `task`), `final` (the finished-run page), `diff` (the
    whole-build diff); the links land in `href_ext` / `final_url` / `build_diff.href_ext`."""
    link = extra_links or (lambda *_a: None)
    index = index or {}
    idx_files = index.get('files') or {}
    git = index.get('git') or {}
    git_ok = bool(git.get('available'))
    task = src.get('task') or ''
    cat = src['files'] if 'files' in src else catalogue(src.get('task_dir'))
    rows = []
    for c in cat:
        ent = idx_files.get(c['rel']) or {}
        vers = ent.get('versions') or []
        writers = provenance(c['rel'], c.get('abs'), task, c['owner'], vers, writes, bashes, act_index)
        out_vers = [{'rev': v.get('rev'), 'sha256': v.get('sha256'), 'size': v.get('size'), 'binary': bool(v.get('binary')),
                     'captured_at': v.get('captured_at'), 'href': _href(v.get('stored')), 'writer': w}
                    for v, w in zip(vers, writers)]
        row = {'path': c['rel'], 'stage': c['owner'], 'owner': c['owner'], 'versioned': bool(c['versioned']),
               'versions': out_vers}
        if out_vers:
            row['stage'] = credit(row, out_vers[-1])
        stored = [v['href'] for v in out_vers if v['href']]
        row['href_latest'] = stored[-1] if stored else 'files/current/' + c['rel']
        row['href_ext'] = link('file', task, c['rel'])
        rows.append(row)
    commits_idx = (git.get('commits') or []) if git_ok else []
    commits = []
    for n, c in zip(_commit_nodes(commits_idx), commits_idx):
        commits.append({'sha': c.get('sha'), 'subject': c.get('subject'), 'time': c.get('time'), 'node': n,
                        'agent_type': _author(bashes, c.get('time')), 'added': c.get('added', 0),
                        'deleted': c.get('deleted', 0), 'href_patch': _href(c.get('stored'))})
    wt = git.get('worktree') if git_ok else None
    pin = git.get('pin') if git_ok else None
    out = {'present': True, 'history': index.get('history') or 'off',
           'base_sha': git.get('base_sha') or src.get('base_sha'), 'head': src.get('head') or git.get('head_seen'),
           'bytes': index.get('bytes', 0), 'cap_mb': index.get('cap_mb', 0), 'git_available': git_ok,
           'final_url': link('final', task, None), 'files': rows, 'commits': commits,
           'worktree': _diff_row(wt) if wt else None,
           'pin': {'sha': pin.get('sha'), 'href': _href(pin.get('stored'))} if pin else None}
    build = git.get('build') if git_ok else None
    if build:
        out['build_diff'] = dict(_diff_row(build), href_ext=link('diff', task, None))
    out['stages'] = rollup(rows, commits, act_counts, labels, triggers, wall)
    rr = [_round_row(r) for r in (perf_rounds or []) if isinstance(r, dict) and r.get('n') is not None]
    if rr:
        out['files'].extend(rr)
        pv = next((s for s in out['stages'] if s['node'] == 'perf_verify'), None)
        if pv is None:
            pv = {'node': 'perf_verify', 'label': labels.get('perf_verify') or PERF_LABELS['perf_verify'], 'rounds': 0,
                  'rework': 0, 'causes': [], 'duration_s': wall.get('perf_verify', 0), 'files': [], 'kind': 'files'}
            out['stages'].append(pv)
        pv['files'] = sorted(pv['files'] + [x['path'] for x in rr])
    ru = [_reuse_row(r) for r in (perf_rounds or []) if isinstance(r, dict) and r.get('n') is not None
          and isinstance(r.get('reuse'), dict)]
    if ru:
        out['files'].extend(ru)
        po = next((s for s in out['stages'] if s['node'] == 'perf_optimize'), None)
        if po is None:
            po = {'node': 'perf_optimize', 'label': labels.get('perf_optimize') or PERF_LABELS['perf_optimize'], 'rounds': 0,
                  'rework': 0, 'causes': [], 'duration_s': wall.get('perf_optimize', 0), 'files': [], 'kind': 'files'}
            out['stages'].append(po)
        po['files'] = sorted(po['files'] + [x['path'] for x in ru])
    return out
