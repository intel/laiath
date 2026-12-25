# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R27 (V16, WP9b, D36): every module the monitor imports resolves inside the sparse checkout an external sidecar
makes, so a monitor fix reaches the next externally started run. Static (ast), no external checkout needed."""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent
REPO = HERE.parents[3]

# Sparse-checkout paths an external caller uses (a leading `/` is a repo-root anchor, a trailing `/` a directory).
SPARSE = [
    'skills/governance/harness-monitor/',
    'skills/governance/harness-run-analysis/scripts/',
    '.claude/agents/',
    '/CLAUDE.md',
    '/AGENTS.md',
    '/.laiath/workflow.md',
    '/.laiath/scripts/check_verdict.py',
]
OPTIONAL_THIRD_PARTY = {'yaml'}  # collect.py imports it inside try/except and falls back to a line parser
# HOOK-CHANGE-TRIAGE 2026-12-13 launch.py (6f63a5976), problems.py (d366e7dee), perf_view.py (7181c9d66) added guarded
# imports with a fallback; the allow-list below did not know them. verdict: TEST-WRONG
# Optional imports that must sit in a `try` whose handler is the fallback: (file, module).
GUARDED_OPTIONAL = {('launch.py', 'cryptography'),  # TLS leaf names; ImportError -> URL host name
                    ('problems.py', 'task_types'),  # after collect._scope_validate(ctx); error -> not a lite task
                    ('perf_view.py', 'stage_io')}   # _stage_io(): own repo, else the monitored tree; error -> None
# collect.py modules of the monitored tree's .laiath/scripts (outside the sparse list): `_scope_validate(ctx)` puts that
# dir on sys.path with its --laiath fallback; the others are imported only after that call (plan RT-2, _roadmap_epic).
MONITORED_TREE = {'scope_validate', 'capabilities', 'task_types'}
# HOOK-CHANGE-TRIAGE 2026-12-19 collect.py imports sweep_state (75bd956a3) and gpu_target (3e8aac03f) from the monitored
# tree's .laiath/scripts through `_sweep_mod(ctx)`, which has the same --laiath fallback as `_scope_validate`; the
# allow-list did not know that route. verdict: TEST-WRONG
# Same rule for the `_sweep_mod` route: sweep_state is imported only inside `_sweep_mod`, the others only after a call.
SWEEP_TREE = {'sweep_state', 'gpu_target'}


def _in_try(path, name):
    """Every `import <name>` / `from <name> ...` in `path` sits in the body of a `try` that has a handler."""
    def _is(n):
        return (isinstance(n, ast.Import) and any(a.name.split('.')[0] == name for a in n.names)) or \
            (isinstance(n, ast.ImportFrom) and n.level == 0 and (n.module or '').split('.')[0] == name)
    tree = ast.parse(path.read_text(encoding='utf-8'))
    every = {id(n) for n in ast.walk(tree) if _is(n)}
    guarded = {id(n) for t in ast.walk(tree) if isinstance(t, ast.Try) and t.handlers
               for s in t.body for n in ast.walk(s) if _is(n)}
    return bool(every) and every <= guarded


def _after_scope_validate(path, name, helper='_scope_validate'):
    """Every `import <name>` in `path` sits in a function that calls `helper(...)` on an earlier line."""
    hits = 0
    for fn in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if not isinstance(fn, ast.FunctionDef):
            continue
        calls = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == helper]
        for n in ast.walk(fn):
            if isinstance(n, ast.Import) and any(a.name.split('.')[0] == name for a in n.names):
                hits += 1
                if not any(c < n.lineno for c in calls):
                    return False
    return hits > 0


def _only_in(path, name, fn_name):
    """Every `import <name>` in `path` sits in the body of function `fn_name`."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    def _is(n):
        return isinstance(n, ast.Import) and any(a.name.split('.')[0] == name for a in n.names)
    every = {id(n) for n in ast.walk(tree) if _is(n)}
    inside = {id(n) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == fn_name
              for n in ast.walk(f) if _is(n)}
    return bool(every) and every <= inside


def _covered(rel, paths=SPARSE):
    rel = rel.replace('\\', '/')
    for p in paths:
        p = p.lstrip('/')
        if rel == p or (p.endswith('/') and rel.startswith(p)):
            return True
    return False


def _imports(path):
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(n, ast.Import):
            out |= {a.name.split('.')[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.add(n.module.split('.')[0])
    return out


def test_monitor_imports_inside_sparse_paths():
    files = sorted((HM / 'scripts').glob('*.py')) + [HM / 'launch.py']
    assert len(files) > 10
    local = {f.stem for f in (HM / 'scripts').glob('*.py')}
    bad = []
    for f in files:
        assert _covered(f.relative_to(REPO).as_posix()), f'{f} is outside the sparse paths'
        for name in sorted(_imports(f)):
            if name in sys.stdlib_module_names or name in local or name in OPTIONAL_THIRD_PARTY:
                continue
            if (f.name, name) in GUARDED_OPTIONAL and _in_try(f, name):
                continue
            if name == 'hra_lib':  # collect.py appends harness-run-analysis/scripts to sys.path
                rel = 'skills/governance/harness-run-analysis/scripts/hra_lib.py'
                if (REPO / rel).is_file() and _covered(rel):
                    continue
            if name in MONITORED_TREE and f.name == 'collect.py':  # .laiath/scripts is outside the sparse list
                src = f.read_text(encoding='utf-8')
                assert 'def _scope_validate' in src and "'scope_validate.py').is_file()" in src and "'laiath'" in src, \
                    'collect._scope_validate lost its --laiath fallback for the sparse checkout'
                assert (REPO / '.laiath' / 'scripts' / f'{name}.py').is_file(), f'.laiath/scripts/{name}.py missing'
                if name == 'scope_validate' or _after_scope_validate(f, name):
                    continue
            # HOOK-CHANGE-TRIAGE 2026-12-19 SWEEP_TREE route added (see SWEEP_TREE above). verdict: TEST-WRONG
            if name in SWEEP_TREE and f.name == 'collect.py':  # same fallback, through _sweep_mod(ctx)
                src = f.read_text(encoding='utf-8')
                assert 'def _sweep_mod' in src and "'sweep_state.py').is_file()" in src and "'laiath'" in src,                     'collect._sweep_mod lost its --laiath fallback for the sparse checkout'
                assert (REPO / '.laiath' / 'scripts' / f'{name}.py').is_file(), f'.laiath/scripts/{name}.py missing'
                if (_only_in(f, name, '_sweep_mod') if name == 'sweep_state'
                        else _after_scope_validate(f, name, helper='_sweep_mod')):
                    continue
            bad.append(f'{f.name}: import {name}')
    assert not bad, 'monitor imports that resolve outside the sparse paths an external caller uses: ' + '; '.join(bad)
    assert not any(_covered(f'.laiath/scripts/{m}.py') for m in MONITORED_TREE | SWEEP_TREE) and _covered('.laiath/scripts/check_verdict.py')
