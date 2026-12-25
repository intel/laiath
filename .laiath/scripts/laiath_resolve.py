#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One resolver for the base remote/branch, the checkout flavour and the environment endpoints.

Scripts and hooks call this module instead of hard-coding a remote name, so the same code runs on the internal
and on the public checkout. Standard library only (no PyYAML).

Base precedence (first hit wins, env may override either half):
  1. env LAIATH_BASE_REMOTE / LAIATH_BASE_BRANCH
  2. `base: <remote>/<branch>` of .laiath/worktree.yaml, unless the value is `auto` or the key is absent
  3. git detection: `git config laiath.baseRemote`; a remote whose URL path is exactly a `canonical:` slug
     (`owner/repo`) of worktree.yaml, or whose name equals one. Among several matches: `upstream`, then the
     remote matching the earliest listed slug, then `origin`, then name order. A fork under another owner never
     matches (full `owner/repo` comparison). Then the remote named by the optional embargo overlay file
     `<embargo>/laiath_base_remote` (internal only; flavour full only); the only remote; `origin`
  4. default `origin/main`

Flavour: `full` when an `<embargo>/` directory exists, else `public`.

CLI: laiath_resolve.py show [--json|--brief]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT = ("origin", "main", "default")
_ENDPOINT_ENV = {
    "hf": ("HF_ENDPOINT",),
    "proxy": ("HTTPS_PROXY", "https_proxy"),
    "no_proxy": ("NO_PROXY", "no_proxy"),
    "crates_proxy": ("LAIATH_CRATES_PROXY",),
}


def _root(root) -> Path:
    return Path(root) if root is not None else Path.cwd()


def _git(root: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _yaml_lines(root: Path) -> list[str]:
    try:
        return (root / ".laiath" / "worktree.yaml").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []


def _yaml_base(root: Path) -> tuple[str, str] | None:
    for ln in _yaml_lines(root):
        m = re.match(r"^base:\s*(\S+)", ln)
        if m:
            val = m.group(1).split("#")[0]
            if val == "auto" or "/" not in val:
                return None
            remote, _, br = val.partition("/")
            return (remote, br) if remote and br else None
    return None


def _yaml_canonical(root: Path) -> list[str]:
    """Slugs of `canonical:` (inline `[a, b]` or following `- x` lines)."""
    out: list[str] = []
    lines = _yaml_lines(root)
    for i, ln in enumerate(lines):
        m = re.match(r"^canonical:\s*(.*)$", ln)
        if not m:
            continue
        rest = m.group(1).split("#")[0].strip()
        if rest.startswith("["):
            out = [s.strip().strip("'\"") for s in rest.strip("[]").split(",") if s.strip()]
        else:
            for nxt in lines[i + 1:]:
                mm = re.match(r"^\s+-\s*(\S+)", nxt)
                if not mm:
                    break
                out.append(mm.group(1).strip("'\""))
        break
    return out


def embargo_present(root=None) -> bool:
    return (_root(root) / "embargo").is_dir()


def embargo_path(rel: str, root=None) -> Path | None:
    """The path of `<rel>` inside the internal-only tree when it exists, else None. Never prints, warns or raises."""
    try:
        if not rel or not str(rel).strip("/\\"):
            return None
        p = _root(root) / "embargo" / str(rel).lstrip("/\\")
        return p if p.exists() else None
    except (OSError, ValueError):
        return None


def flavour(root=None) -> str:
    return "full" if embargo_present(root) else "public"


def _remotes(root: Path) -> dict[str, str]:
    out = _git(root, "remote", "-v") or ""
    res: dict[str, str] = {}
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) >= 2:
            res.setdefault(parts[0], parts[1])
    return res


def _url_slug(url: str) -> str:
    """`owner/repo` path of a git URL (https, ssh or scp form), lowercase, without `.git`; "" when none."""
    u = url.strip().lower().rstrip("/")
    u = u.split("://", 1)[-1]
    u = u.split("@", 1)[-1]
    path = u.split(":", 1)[1] if ":" in u.split("/", 1)[0] else u.partition("/")[2]
    path = path.lstrip("/")
    if path.endswith(".git"):
        path = path[:-4]
    return path


def _canonical_hits(remotes: dict[str, str], slugs: list[str]) -> list[tuple[str, int]]:
    hits = []
    for n, url in remotes.items():
        path = _url_slug(url)
        for i, s in enumerate(slugs):
            if path == s or path.endswith("/" + s) or s == n.lower():
                hits.append((n, i))
                break
    return hits


def _detect_remote(root: Path) -> tuple[str, str] | None:
    remotes = _remotes(root)
    if not remotes:
        return None
    cfg = _git(root, "config", "laiath.baseRemote")
    if cfg and cfg in remotes:
        return cfg, "git-canonical"
    slugs = [s.lower() for s in _yaml_canonical(root)]
    if slugs:
        hits = _canonical_hits(remotes, slugs)
        if hits:
            pick = min(hits, key=lambda h: (h[0] != "upstream", h[1], h[0] != "origin", h[0]))[0]
            return pick, "git-canonical"
    ov = embargo_path("laiath_base_remote", root)
    if ov is not None:
        try:
            name = ov.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        except (OSError, IndexError):
            name = ""
        if name and name in remotes:
            return name, "git-embargo"
    if len(remotes) == 1:
        return next(iter(remotes)), "git-single"
    return None


def _detect_branch(root: Path, remote: str) -> str:
    sym = _git(root, "symbolic-ref", "-q", f"refs/remotes/{remote}/HEAD")
    prefix = f"refs/remotes/{remote}/"
    if sym and sym.startswith(prefix) and len(sym) > len(prefix):
        return sym[len(prefix):]
    return "main"


def base_ref(root=None) -> tuple[str, str, str]:
    """(remote, branch, source); source in env|worktree.yaml|git-canonical|git-embargo|git-single|default."""
    try:
        r = _root(root)
        env_remote = os.environ.get("LAIATH_BASE_REMOTE", "").strip()
        env_branch = os.environ.get("LAIATH_BASE_BRANCH", "").strip()
        y = _yaml_base(r)
        if y:
            remote, branch, source = y[0], y[1], "worktree.yaml"
        else:
            det = _detect_remote(r)
            if det:
                remote, source = det
                branch = _detect_branch(r, remote)
            else:
                remote, branch, source = DEFAULT
        if env_remote or env_branch:
            if env_remote and not env_branch and env_remote != remote:
                branch = _detect_branch(r, env_remote)
            remote = env_remote or remote
            branch = env_branch or branch
            source = "env"
        return remote, branch, source
    except Exception:  # never raises: a broken checkout resolves to the default
        return DEFAULT


def base_remote(root=None) -> str:
    return base_ref(root)[0]


def base_branch(root=None) -> str:
    return base_ref(root)[1]


def endpoints(env=None) -> dict:
    """Endpoint values from the environment only; unset -> None. No host is hard-coded."""
    env = os.environ if env is None else env
    res = {}
    for key, names in _ENDPOINT_ENV.items():
        res[key] = next((env[n] for n in names if env.get(n)), None)
    return res


def _yaml_hf_endpoint(root: Path) -> str:
    for ln in _yaml_lines(root):
        m = re.match(r"^hf_endpoint:\s*(\S+)", ln)
        if m:
            return m.group(1).split("#")[0].strip("'\"")
    return ""


def hf_endpoint(root=None, env=None) -> str:
    """HF endpoint: env HF_ENDPOINT, else `hf_endpoint:` of .laiath/worktree.yaml, else "" (caller applies the public default)."""
    try:
        env = os.environ if env is None else env
        ep = (env.get("HF_ENDPOINT") or "").strip()
        return ep or _yaml_hf_endpoint(_root(root))
    except Exception:  # never raises
        return ""


def show(root=None) -> dict:
    remote, branch, source = base_ref(root)
    ep = endpoints()
    return {
        "base": f"{remote}/{branch}",
        "base_remote": remote,
        "base_branch": branch,
        "source": source,
        "flavour": flavour(root),
        "embargo_present": embargo_present(root),
        "hf_endpoint": hf_endpoint(root),
        # status only: never print a proxy or endpoint value
        "endpoints": {k: ("set" if v else "unset") for k, v in ep.items()},
    }


def _brief(d: dict) -> list[str]:
    ep = d["endpoints"]
    return [
        f"base: {d['base']} (source: {d['source']})",
        f"flavour: {d['flavour']}",
        f"embargo_present: {str(d['embargo_present']).lower()}",
        f"hf_endpoint: {ep['hf']}; proxy: {ep['proxy']}; no_proxy: {ep['no_proxy']}",
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="laiath_resolve.py")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("show")
    s.add_argument("--json", action="store_true")
    s.add_argument("--brief", action="store_true")
    s.add_argument("--root", default=None)
    try:
        a = ap.parse_args(argv)
    except SystemExit:
        return 2
    if a.cmd != "show":
        ap.print_usage(sys.stderr)
        return 2
    d = show(a.root)
    if a.json:
        print(json.dumps(d, indent=2, sort_keys=True))
    elif a.brief:
        print("\n".join(_brief(d)))
    else:
        for k, v in d.items():
            print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
