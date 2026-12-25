# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Local-run launcher: monitor an interactive Claude Code session on this box (read-only). Stdlib only."""
import argparse
import os
import re
import subprocess
import sys
import webbrowser
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import collect  # noqa: E402
import render_static  # noqa: E402
import server  # noqa: E402


def project_slug(repo):
    return re.sub(r'[^A-Za-z0-9]', '-', str(Path(repo).resolve()))


def _project_dir(home, repo):
    """`<home>/.claude/projects/<slug>` (exact, else case-insensitive), or None."""
    root = Path(home) / '.claude' / 'projects'
    slug = project_slug(repo)
    d = root / slug
    if d.is_dir():
        return d
    if root.is_dir():
        for p in root.iterdir():
            if p.is_dir() and p.name.lower() == slug.lower():
                return p
    return None


def _no_project_dir(home, slugs):
    root = Path(home) / '.claude' / 'projects'
    dirs = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    newest = sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)[:5]
    print(f'no Claude Code project dir {" or ".join(repr(s) for s in slugs)} under {root}; newest: '
          + ', '.join(p.name for p in newest), file=sys.stderr)
    raise SystemExit(2)


def find_projects_dir(home, repo):
    """Project dir of `repo`; exit 2 listing newest dirs when absent."""
    d = _project_dir(home, repo)
    if d is None:
        _no_project_dir(home, [project_slug(repo)])
    return d


def main_checkout(repo):
    """Main checkout of a linked worktree `repo` (common dir `<main>/.git`), else None."""
    repo = Path(repo).resolve()
    gd = collect.git_dirs(repo)
    if gd is None:
        return None
    common = Path(gd[1])
    if common.name == '.git' and common.parent.resolve() != repo:
        return common.parent.resolve()
    return None


def _newest_jsonl(d):
    times = [f.stat().st_mtime for f in Path(d).glob('*.jsonl')]
    return max(times) if times else -1.0


def session_repo(home, repo, sid=None):
    """(repo, project dir) of the session: `repo` or its main checkout. With `sid`, the candidate whose project dir
    holds `<sid>.jsonl`; otherwise (or when none does) the one with the newest transcript."""
    repo = Path(repo).resolve()
    cands = [repo]
    main = main_checkout(repo)
    if main is not None and main != repo:
        cands.append(main)
    found = [(c, d) for c in cands for d in [_project_dir(home, c)] if d is not None]
    if not found:
        _no_project_dir(home, [project_slug(c) for c in cands])
    if sid:
        holding = [cd for cd in found if (cd[1] / f'{sid}.jsonl').is_file()]
        if holding:
            return holding[0]
    return max(found, key=lambda cd: _newest_jsonl(cd[1]))  # first wins on a tie (repo before main)


def build_argv(ns):
    home = ns.home or str(Path.home())
    sid = getattr(ns, 'session_id', None)
    repo, pdir = session_repo(home, Path(ns.repo).resolve(), sid)
    if repo != Path(ns.repo).resolve():
        print(f'session repo: {repo} (project dir {pdir.name})', file=sys.stderr)
    state_root = Path(__file__).resolve().parents[4] / '.laiath' / 'tmp' / 'harness_monitor' / project_slug(repo)
    state = ns.state_dir or str(state_root / collect._safe_sid(sid) if sid else state_root)  # one state dir per session
    host = getattr(ns, 'host', None) or '127.0.0.1'
    argv = ['--port', str(ns.port), '--host', host, '--home', str(home), '--laiath', str(repo),
            '--projects-dir', str(pdir)]
    if ns.task:
        task = Path(ns.task)
        if not task.is_absolute():
            task = repo / task
        if not task.is_dir():
            print(f'warning: task dir does not exist: {task}', file=sys.stderr)
        argv += ['--task-dir', str(task)]
    if sid:
        argv += ['--session-id', str(sid)]
    if getattr(ns, 'tls_cert', None):
        argv += ['--tls-cert', ns.tls_cert, '--tls-key', ns.tls_key]
    return argv + ['--out', state, '--env', 'local', '--interval', '5']


def start_machine_watch(repo, until_pid, popen=subprocess.Popen):
    """Start `validation_status.py machine-watch --until-pid <pid>` (default out `.laiath/.machine-liveness.json`).

    The watcher exits with `until_pid`. A launch failure is logged and ignored: the page still serves.
    On Windows it gets its own hidden console (CREATE_NO_WINDOW): a monitor started without a console must not make
    the watcher open a terminal window.
    """
    argv = [sys.executable, str(Path(repo) / '.laiath' / 'scripts' / 'validation_status.py'), 'machine-watch',
            '--until-pid', str(until_pid)]
    kw = {'stdin': subprocess.DEVNULL}
    if os.name == 'nt':
        kw['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)
    try:
        return popen(argv, **kw)
    except Exception as e:  # noqa: BLE001 -- best effort, never block the monitor
        print(f'warning: machine-watch not started: {e}', file=sys.stderr)
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description='harness monitor for a local interactive Claude Code session')
    ap.add_argument('--repo', required=True)
    ap.add_argument('--task')
    ap.add_argument('--session-id', dest='session_id', help='bind the monitor to this Claude Code session id')
    ap.add_argument('--port', type=int, default=18799)  # plan 4.3; 0 = ephemeral
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--tls-cert', dest='tls_cert')
    ap.add_argument('--tls-key', dest='tls_key')
    ap.add_argument('--open', action='store_true')
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--single-file', action='store_true', dest='single_file')
    ap.add_argument('--out')
    ap.add_argument('--home')
    ap.add_argument('--state-dir', dest='state_dir')
    ns = ap.parse_args(argv)
    if bool(ns.tls_cert) != bool(ns.tls_key):
        ap.error('--tls-cert and --tls-key must be given together')
    if ns.once and not ns.out:
        ap.error('--once requires --out')
    sargv = build_argv(ns)
    state = sargv[sargv.index('--out') + 1]
    if ns.once:
        rc = server.main(sargv + ['--once'])
        if rc:
            return rc
        rargv = ['--snapshot', str(Path(state) / 'snapshot.json'), '--out', ns.out]
        files_dir = Path(state) / 'files'
        if files_dir.is_dir():
            rargv += ['--files-dir', str(files_dir)]
        if ns.single_file:
            rargv.append('--single-file')
        render_static.main(rargv)
        print(ns.out)
        return 0

    def ready(url):
        print(f'Harness monitor (local): {url}', flush=True)
        if ns.open:
            webbrowser.open(url)

    start_machine_watch(sargv[sargv.index('--laiath') + 1], os.getpid())
    return server.main(sargv, on_ready=ready)


if __name__ == '__main__':
    sys.exit(main())
