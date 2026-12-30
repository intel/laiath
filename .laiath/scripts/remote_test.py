#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run a command on a named remote box against the working tree, offline, and return its rc.

    remote_test.py --box <user@host> [--image <img>] [--gpu] [--cache <dir>] [--online]
                   [--ssh "<ssh cmd>"] [--dry-run] -- <cmd...>

What it does (plan.md rev7 C-RECIPE; skill skills/pipeline/remote-build-test.md):
  1. Tree: `laiath/` of the working tree (uncommitted files included) without any `target` or `.git` entry, plus
     each side file the crates' build scripts read outside `laiath/` (found by scanning
     `laiath/crates/*/build.rs` for `../` path literals, not listed here), kept at its repo-relative place so the
     build scripts' default paths resolve with no env hint; likewise each file outside `laiath/` that a crate `.rs`
     file compiles in with an `include_str!`/`include_bytes!` `../` literal. The tar is streamed over ssh into a
     fresh remote dir.
  2. Run: with --image, `docker run --rm` (`--device /dev/dri` with --gpu), the cargo cache (--cache, default
     `$HOME/.laiath-linux-build-cargo` on the box) mounted as CARGO_HOME, CARGO_NET_OFFLINE=true unless
     --online, `setvars.sh` sourced when present, files chowned back to the ssh user. Without --image the box
     shell runs the command (offline env, `~/.config/laiath/env.sh` sourced when present, `$HOME/.cargo/bin` on
     PATH). Workdir is `<remote dir>/laiath`.
  3. Prints `REMOTE-TEST box=<box> image=<img|none> tree=<12 hex of sha256 of the tar list> side=<n>` first, then
     the command output; exits with the command's rc (255 for ssh errors, after `REMOTE-TEST-ERROR <step>`);
     removes the remote dir. --dry-run prints the ssh lines and the tar list and runs nothing.

Container mode (`--container <name>`, optionally `--sync`; skill S-597 "--container"): no image, no tmp dir. The
tracked + untracked-not-ignored files under `laiath/` (minus `target`), `workloads/`, `tools/`, `.laiath/scripts/`,
`skills/`, plus every file under `$LAIATH_TASK_DIR`, are streamed as tar over ssh into
`docker exec -i <name> flock <lock> bash -c <CONTAINER_SHIP_SH>` (additive: nothing is deleted, `/work/laiath/target`
persists; the container-local flock serializes concurrent ships, so the container needs util-linux `flock`; the tar
goes to a staging dir under /work and only changed files are renamed into place, so a command already running in
/work never reads a half-written file), then the
command runs through `docker exec -i -w /work <name> bash -lc` with `~/.config/laiath/env.sh` sourced when present.
`--sync` is the `LAIATH_GPU_SYNC` hook (contract of local_sync.py): env LAIATH_SYNC_COMMIT, LAIATH_CASE_CMD,
LAIATH_TASK_DIR; refuses when the shipped tracked files differ from the commit (HEAD on a clean tree, or the
validation_status snapshot commit of a dirty one; a base commit passes only on the same terms); ships, then prints `SYNCED <sha>` and
`EXEC cd '/work' && <cmd>` (hook contract: docs/harness/gpu-sync-contract.md). The container name is required and has no default; --image/--gpu/--cache/--online are refused.

Both modes ship through one body (`_ship_body`): commit blobs (LF, git mode, symlinks) for every committed name in --sync,
and index blobs for every tracked name unchanged against the index in a plain ship (so an ad-hoc command on a synced
workdir changes no file and keeps `.synced_commit`), a completion member, prune of names dropped since the last ship, `tar -m`. With LAIATH_SYNC_TREE=base the target is
`<workdir>.base` (`--container` + base is refused `base-needs-workdir`).

Bare-box mode (`--workdir <dir>`, optionally `--sync`; no docker): same file set and `--sync` contract as container
mode, shipped by `workdir_ship_sh` into `<dir>` on the box shell (refuses a dir with `.git` or a non-empty dir without
the `.laiath-remote-workdir` marker; flock or a bounded mkdir lock), run through `bash -lc` (setvars.sh and env.sh
sourced when present, `$HOME/.cargo/bin` on PATH, offline). Use one workdir per task. Excludes the container flags.

<cmd...>: one argument is a shell string (so `a && b` works); several arguments are quoted and joined.
The box, the image and the cache are arguments: nothing about a machine or a test is a default here.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TREE_DIR = "laiath"
PRUNE = {"target", ".git"}
DEFAULT_CACHE = "$HOME/.laiath-linux-build-cargo"
SETVARS = "/opt/intel/oneapi/setvars.sh"
# a `../`-prefixed path literal in a build script (e.g. `{manifest}/../../../<rel>`)
_UP_RE = re.compile(r"((?:\.\./)+)([^\s\"'`;(){},]+)")


def _walk(root: Path, base: Path) -> list[str]:
    """Repo-relative posix names of the files (and symlinks) under `root`, pruning `target` and `.git`."""
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in PRUNE)
        for d in list(dirnames):
            p = Path(dirpath) / d
            if p.is_symlink():
                dirnames.remove(d)
                out.append(p.relative_to(base).as_posix())
        for f in filenames:
            if f in PRUNE:
                continue
            out.append((Path(dirpath) / f).relative_to(base).as_posix())
    return out


def scan_side_files(repo: Path) -> list[str]:
    """Files outside `laiath/` that a crate build script names with a `../` literal (repo-relative, sorted)."""
    found: set[str] = set()
    for bs in sorted((repo / TREE_DIR / "crates").glob("*/build.rs")):
        crate_dir = bs.parent
        for line in bs.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lstrip().startswith("//"):
                continue
            for m in _UP_RE.finditer(line):
                target = Path(os.path.normpath(crate_dir / (m.group(1) + m.group(2))))
                try:
                    rel = target.relative_to(repo)
                except ValueError:
                    continue
                if rel.parts and rel.parts[0] == TREE_DIR:
                    continue  # inside laiath/: shipped with the tree
                if target.is_dir():
                    found.update(_walk(target, repo))
                elif target.exists():
                    found.add(rel.as_posix())
                else:
                    print(f"REMOTE-TEST-WARN side-file-missing {rel.as_posix()} (named in {bs.name} of "
                          f"{crate_dir.name})", file=sys.stderr)
    found.update(scan_include_files(repo))
    return sorted(found)


# `include_str!("../x")` / `include_bytes!("../x")`: a compile-time read relative to the source file's dir
_INCLUDE_RE = re.compile(r"include_(?:str|bytes)!\(\s*\"((?:\.\./)+[^\"]+)\"")


def scan_include_files(repo: Path) -> set[str]:
    """Files outside `laiath/` that a crate source file (`src`, `tests`, any `.rs`) compiles in with an
    `include_str!` / `include_bytes!` `../` literal (a lib-test build fails with `couldn't read` without them)."""
    found: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(repo / TREE_DIR / "crates", followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in PRUNE]
        for f in filenames:
            if not f.endswith(".rs"):
                continue
            src = Path(dirpath) / f
            text = src.read_text(encoding="utf-8", errors="replace")
            if "include_" not in text:
                continue
            for m in _INCLUDE_RE.finditer(text):
                target = Path(os.path.normpath(src.parent / m.group(1)))
                try:
                    rel = target.relative_to(repo)
                except ValueError:
                    continue
                if rel.parts and rel.parts[0] == TREE_DIR:
                    continue  # inside laiath/: shipped with the tree
                if target.is_file():
                    found.add(rel.as_posix())
                else:
                    print(f"REMOTE-TEST-WARN side-file-missing {rel.as_posix()} (included by "
                          f"{src.relative_to(repo).as_posix()})", file=sys.stderr)
    return found


def tar_list(repo: Path) -> tuple[list[str], list[str]]:
    """(all tar names, side-file names). Tree first, then side files, each sorted, no duplicates."""
    side = scan_side_files(repo)
    tree = sorted(_walk(repo / TREE_DIR, repo))
    seen = set(tree)
    return tree + [s for s in side if s not in seen], side


def tree_hash(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()[:12]


def _cache_expr(cache: str | None) -> str:
    # the default keeps `$HOME` for the remote shell to expand; a given dir is quoted
    return f'"{DEFAULT_CACHE}"' if not cache else shlex.quote(cache)


_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def join_cmd(toks: list[str]) -> str:
    """The remote shell line of the `-- <command...>` tokens. One token is a shell line as is. An env prefix in front
    of ONE token (`env ZE_AFFINITY_MASK=0 '<line>'`, `A=1 '<line>'`: a wrapper that pins a card and gets the harness
    command as one quoted argument) becomes `{ export A=1; <line>\n}`: `env A=1 '<line>'` would exec the whole line as
    a program name (rc 127, HG-007 follow-up). The group keeps `cd "$D" && ` in front of the whole line, so a failed
    cd never runs the rest without the pin. Anything else is `shlex.join`."""
    if len(toks) == 1:
        return toks[0]
    head = toks[1:-1] if toks[0] == "env" else toks[:-1]
    if head and all(_ASSIGN_RE.match(t) for t in head):
        pairs = [t.partition("=") for t in head]
        return "{ export " + " ".join(f"{k}={shlex.quote(v)}" for k, _, v in pairs) + "; " + toks[-1] + "\n}"
    return shlex.join(toks)


def compose(args: argparse.Namespace, remote_dir: str) -> dict[str, str]:
    """The three remote shell commands: ship (tar on stdin), run, clean."""
    cmd = join_cmd(args.cmd)
    container = getattr(args, "container", None)
    workdir = getattr(args, "workdir", None)
    stamp = getattr(args, "stamp_sha", None)  # the --sync ship writes `.synced_commit`
    if workdir:
        return {"ship": f"bash -c {shlex.quote(workdir_ship_sh(workdir, stamp))}",
                "run": workdir_run(workdir, cmd, bool(getattr(args, "no_ship", False))), "clean": ""}
    if container:
        name = shlex.quote(container)
        inner = f"[ -f {CONTAINER_ENV} ] && . {CONTAINER_ENV}; cd {CONTAINER_WORKDIR} && {cmd}"
        # one extraction at a time: concurrent wrapper calls (a case and the run's machine sampler) racing on the
        # same names fail tar's unlink+create with `Cannot open: File exists`; the staged, rename-only ship keeps a
        # command running in /work (a cargo build) from ever reading a half-written file
        body = shlex.quote(_ship_body(CONTAINER_WORKDIR, stamp))
        return {"ship": f"docker exec -i {name} flock {CONTAINER_SHIP_LOCK} bash -c {body}",
                "run": f"docker exec -i -w {CONTAINER_WORKDIR} {name} bash -lc {shlex.quote(inner)}",
                "clean": ""}
    rd = shlex.quote(remote_dir)
    ship = f"mkdir -p {rd} && tar -xf - -C {rd}"
    clean = f"rm -rf {rd}"
    offline = "" if args.online else "export CARGO_NET_OFFLINE=true; "
    setvars = f'[ -f {SETVARS} ] && . {SETVARS} >/dev/null 2>&1; '
    if args.image:
        inner = (f"set +e; {setvars}cd /work/{TREE_DIR} || exit 127; {cmd}\nrc=$?; "
                 f'chown -R "$HOST_UID:$HOST_GID" /work 2>/dev/null; exit $rc')
        gpu = ""
        if args.gpu:
            gpu = ('GRP=$(stat -c %g /dev/dri/render* 2>/dev/null | head -n 1); '
                   'GPUARGS="--device /dev/dri"; [ -n "$GRP" ] && GPUARGS="$GPUARGS --group-add $GRP"; ')
        run = (f"CACHE={_cache_expr(args.cache)}; mkdir -p \"$CACHE\"; {gpu}"
               f"docker run --rm {'$GPUARGS ' if args.gpu else ''}"
               f"-e CARGO_HOME=/cargo-cache "
               f"{'' if args.online else '-e CARGO_NET_OFFLINE=true '}"
               f"-e HOST_UID=$(id -u) -e HOST_GID=$(id -g) "
               f'-v "$CACHE":/cargo-cache -v {rd}:/work -w /work/{TREE_DIR} '
               f"{shlex.quote(args.image)} bash -c {shlex.quote(inner)}")
    else:
        # the ssh shell is non-login: source env.sh and put rustup's cargo on PATH, as workdir_run does
        run = (f"{offline}{setvars}[ -f {CONTAINER_ENV} ] && . {CONTAINER_ENV}; "
               f'export PATH="$HOME/.cargo/bin:$PATH"; cd {rd}/{TREE_DIR} || exit 127; {cmd}')
    return {"ship": ship, "run": run, "clean": clean}


CONTAINER_WORKDIR = "/work"
CONTAINER_ROOTS = ("laiath/", "workloads/", "tools/", ".laiath/scripts/", "skills/")
CONTAINER_ENV = "~/.config/laiath/env.sh"
CONTAINER_SHIP_LOCK = "/tmp/laiath-remote-test-ship.lock"  # container-local path, never on the host

WORKDIR_DEFAULT = "$HOME/laiath"
WORKDIR_MARKER = ".laiath-remote-workdir"


_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def _msys_root() -> str:
    """Git Bash (MSYS) root as `C:/.../Git` from `cygpath -m /` ('' off Windows or when cygpath is absent)."""
    if sys.platform != "win32":
        return ""
    try:
        p = subprocess.run(["cygpath", "-m", "/"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return p.stdout.strip().rstrip("/") if p.returncode == 0 else ""


def posix_workdir(workdir: str, env, msys_root: str | None = None) -> str:
    """Undo Git Bash (MSYS) argument conversion of a POSIX `--workdir`: `bash -c "python remote_test.py --workdir
    /home/u/x"` hands the native python `C:/Program Files/Git/home/u/x`, which the box shell then reads as a path
    relative to `$HOME` (the 12-08 s2q ship landed in `/home/user/C:/Program Files/Git/home/user/laiath-s2q`, and the
    relative STAMP path was never found: STAMP-CHECK `missing`). The box is POSIX, so a drive-letter workdir under the
    MSYS root (`cygpath -m /`, env EXEPATH or its parent when it ends in `/bin`, MSYS_ROOT) loses that root. Anything
    else is returned as given (the caller refuses a drive-letter path that is left)."""
    if not _DRIVE_RE.match(workdir):
        return workdir
    d = workdir.replace("\\", "/")
    roots = [msys_root if msys_root is not None else _msys_root()]
    for key in ("EXEPATH", "MSYS_ROOT"):
        r = (env.get(key) or "").replace("\\", "/").rstrip("/")
        if r:
            roots += [r[:-4], r] if r.lower().endswith("/bin") else [r]
    for root in roots:
        root = (root or "").rstrip("/")
        if root and d.lower().startswith(root.lower() + "/"):
            return d[len(root):]
    return workdir


def _dir_expr(workdir: str) -> str:
    """Remote shell expression for the workdir: `$HOME`/`~` prefixes stay expandable (double quotes), else quoted."""
    if workdir.startswith("~/"):
        workdir = "$HOME/" + workdir[2:]
    if workdir.startswith("$HOME"):
        return '"' + workdir.replace('"', '\\"') + '"'
    return shlex.quote(workdir)


# The tar is unpacked (`tar -m`: box-clock mtimes) into a staging dir on the target filesystem, then each entry whose
# content or exec bit differs is moved into place with rename(2) (atomic: a concurrent reader sees the old or the new
# file, never a partial one, which tar's in-place unlink+create+write allowed); unchanged files are not touched. The
# EXIT trap drops the stage (and the mkdir ship lock of the workdir wrapper).
_SHIP_SH = r"""set -eo pipefail
D=@D@
W=$(cd "$D" && pwd -P)
s=$(mktemp -d "$W"/.laiath-ship.XXXXXX)
trap 'rm -rf "$s" "$s.list" "$s.old" "$s.rm" "$s.shipped"; rmdir "$W/.ship.lock" 2>/dev/null || true' EXIT
now=$(date +%s)
nchg=0
chg() { if [ "$nchg" = 0 ]; then rm -f "$W/.synced_commit" "$W/.synced_ship"; fi; nchg=$((nchg+1)); }
tar -m -xf - -C "$s"
@DONE@
cd "$s"
@LIST@
@PRUNE@
find . -mindepth 1 -type d -print0 | (cd "$W" && xargs -0 -r mkdir -p)
while IFS= read -r -d '' f; do
  w="$W/$f"
  @INWAY@
  if [ ! -L "$f" ] && [ ! -L "$w" ] && [ -f "$w" ] && cmp -s "$f" "$w" && { { [ -x "$f" ] && [ -x "$w" ]; } || { [ ! -x "$f" ] && [ ! -x "$w" ]; }; }; then continue; fi
  chg
  mv -fT "$f" "$w"
done < <(find . ! -type d -print0)
@SAVE@
@DEL@
cd "$W"
cut=$((now+60)); k=0; first=-
while IFS= read -r -d '' p; do
  chg
  rm -f -- "$p"
  if [ "$first" = - ]; then first=${p#./}; fi
  k=$((k+1))
done < <(find . -type f -path '*/target/*' -not -path '*/.laiath-ship.*' -newermt "@$cut" -print0)
o=$(find . -type f -not -path '*/target/*' -not -path '*/.laiath-ship.*' -newermt "@$cut" | wc -l)
if [ $((k+o)) -gt 0 ]; then echo "FUTURE-MTIME removed n=$k first=$first outside=$o"; fi
@STAMP@
echo "SHIP-DIR $W"
"""

_SHIP_LIST = r"""find . -type f | sed -e 's|^\./||' -e '/^\.synced_commit$/d' -e '/^\.synced_manifest$/d' | LC_ALL=C sort > "$s.list"
"""

_SHIP_DEL = r"""if [ -f "$W/.synced_manifest" ]; then
  LC_ALL=C sort "$W/.synced_manifest" > "$s.old"
  LC_ALL=C comm -23 "$s.old" "$s.list" > "$s.rm"
  while IFS= read -r n; do
    case "$n" in
      "") ;;
      /*|..|../*|*/..|*/../*) echo "SHIP-ERROR bad manifest name: $n" >&2; exit 1 ;;
    esac
  done < "$s.rm"
  while IFS= read -r n; do
    if [ -n "$n" ] && { [ -f "$W/$n" ] || [ -L "$W/$n" ]; }; then chg; rm -f -- "$W/$n"; fi
  done < "$s.rm"
fi
cp "$s.list" "$W/.synced_manifest.tmp" && mv -f "$W/.synced_manifest.tmp" "$W/.synced_manifest"
"""

SHIP_COMPLETE = ".laiath-ship-complete"
SHIPPED_LIST = ".laiath-shipped"

_SHIP_DONE = r"""if [ ! -e "$s/@COMPLETE@" ]; then echo "remote_test: ship incomplete" >&2; exit 1; fi
rm -f "$s/@COMPLETE@"
"""

# prune: names of the previous `.laiath-shipped` NUL list absent from the new tar and under CONTAINER_ROOTS
_SHIP_PRUNE = r"""find . ! -type d -print0 | while IFS= read -r -d '' f; do printf '%s\0' "${f#./}"; done > "$s.shipped"
declare -A keep=()
while IFS= read -r -d '' n; do keep["$n"]=1; done < "$s.shipped"
if [ -f "$W/@SHIPPED@" ]; then while IFS= read -r -d '' n; do
if [ -n "${keep[$n]+x}" ]; then continue; fi
case "$n" in @ROOTS@) ;; *) continue ;; esac
case "$n" in ../*|*/../*|*/..|*//*|*/target/*) continue ;; esac
w="$W/$n"
if [ -L "$w" ]; then chg; rm -f "$w" || true; elif [ -d "$w" ]; then continue; elif [ -e "$w" ]; then chg; rm -f "$w" || true; fi
p="$n"; while [ "${p#*/}" != "$p" ]; do p="${p%/*}"; rmdir "$W/$p" 2>/dev/null || true; done
done < "$W/@SHIPPED@"; fi
"""

_SHIP_INWAY = r"""if [ -d "$w" ] && [ ! -L "$w" ]; then chg; rmdir "$w"; fi"""

_SHIP_SAVE = r"""cat "$s.shipped" > "$W/@SHIPPED@.tmp"
mv -fT "$W/@SHIPPED@.tmp" "$W/@SHIPPED@"
"""


def ship_script(workdir: str, stamp_sha: str | None = None, manifest: bool = False,
                complete: bool = False, prune: bool = False) -> str:
    """Bash text that stages the tar on stdin under `workdir` and renames changed files into place (remote mtime via
    tar -m). `.synced_commit` is removed right before the first change of the tree and written last when
    `stamp_sha` is set; `manifest` also deletes names the previous `.synced_manifest` listed and the new tar lacks.
    `complete`: the stream must end with the zero-length `.laiath-ship-complete` member, else rc 1 `ship incomplete`
    and nothing moves. `prune` (the remote_test ship of both modes): names of the previous `.laiath-shipped` NUL list
    that are absent from the new tar and under CONTAINER_ROOTS are removed (symlink or file `rm -f`, a real dir
    skipped, then `rmdir` of each parent bottom-up, never the workdir), a real dir in the way of a file is `rmdir`'d
    in the move loop, and the new list is moved into place after the moves. Every removal counts as a change."""
    # ship id first, stamp last: a reader that reads stamp then id never pairs an old id with a re-written stamp
    stamp = ('if [ "$nchg" != 0 ] || [ ! -f "$W/.synced_ship" ]; then printf \'%s\\n\' "$now-${s##*.}" > '
             '"$W/.synced_ship.tmp" && mv -f "$W/.synced_ship.tmp" "$W/.synced_ship"; fi\n'
             "printf '%s\\n' " + shlex.quote(stamp_sha) + ' > "$W/.synced_commit.tmp" && '
             'mv -f "$W/.synced_commit.tmp" "$W/.synced_commit"') if stamp_sha else ":"
    roots = "|".join(r + "*" for r in CONTAINER_ROOTS)
    return (_SHIP_SH.replace("@D@", _dir_expr(workdir))
            .replace("@DONE@", _SHIP_DONE.replace("@COMPLETE@", SHIP_COMPLETE) if complete else ":")
            .replace("@LIST@", _SHIP_LIST if manifest else ":")
            .replace("@PRUNE@", _SHIP_PRUNE.replace("@ROOTS@", roots) if prune else ":")
            .replace("@INWAY@", _SHIP_INWAY if prune else ":")
            .replace("@SAVE@", _SHIP_SAVE if prune else ":")
            .replace("@SHIPPED@", SHIPPED_LIST)
            .replace("@DEL@", _SHIP_DEL if manifest else ":").replace("@STAMP@", stamp))


def _ship_body(workdir: str, stamp_sha: str | None = None) -> str:
    """The one remote_test ship body of both modes: `ship_script` with the completion member and the prune. With
    `stamp_sha` (the --sync ship) it writes `.synced_ship` and `.synced_commit` last; any change removes both first
    (stamp contract: docs/harness/gpu-sync-contract.md)."""
    return ship_script(workdir, stamp_sha=stamp_sha, complete=True, prune=True)


# container wrapper: the body into /work (the container-local flock around it is in compose)
CONTAINER_SHIP_SH = _ship_body(CONTAINER_WORKDIR)


def workdir_ship_sh(workdir: str, stamp_sha: str | None = None) -> str:
    """Bare-box ship script (bash, tar on stdin): the one `_ship_body` into the workdir.
    Refuses (rc 1, reason on stderr) a dir holding `.git` or a non-empty dir without the marker file; serialized by
    flock when present, else by a bounded `mkdir` lock."""
    return (
        f"set -eo pipefail; D={_dir_expr(workdir)}; mkdir -p \"$D\"; "
        'if [ -e "$D/.git" ]; then echo "remote_test: $D contains .git; refusing to overwrite" >&2; exit 1; fi; '
        f'if [ ! -f "$D/{WORKDIR_MARKER}" ] && [ -n "$(ls -A "$D")" ]; then '
        f'echo "remote_test: $D is non-empty without {WORKDIR_MARKER}; refusing to overwrite" >&2; exit 1; fi; '
        f': > "$D/{WORKDIR_MARKER}"; '
        'if command -v flock >/dev/null 2>&1; then exec 9>"$D/.ship.flock"; flock -w 600 9; '
        'else n=0; until mkdir "$D/.ship.lock" 2>/dev/null; do n=$((n+1)); '
        '[ "$n" -gt 600 ] && { echo "remote_test: ship lock timeout" >&2; exit 1; }; sleep 1; done; '
        'trap \'rmdir "$D/.ship.lock" 2>/dev/null || true\' EXIT; fi; '
        + _ship_body(workdir, stamp_sha)
    )


def workdir_run(workdir: str, cmd: str, no_ship: bool = False) -> str:
    """Box-shell run line: oneAPI and env.sh sourced when present, cargo on PATH, offline, cd into the workdir.
    `no_ship` (LAIATH_GPU_NO_SHIP): cd into the dir only when it holds `.laiath-shipped`; else a stderr note, cwd
    stays $HOME, the command runs (never refused, the dir is never created or written)."""
    cd = ('if [ -f "$D/.laiath-shipped" ]; then cd "$D" || exit 1; '
          'else echo "remote_test: no-ship-unsynced $D; cwd stays \\$HOME" >&2; fi; '
          if no_ship else 'cd "$D" && ')
    inner = (f"D={_dir_expr(workdir)}; [ -f {SETVARS} ] && . {SETVARS} >/dev/null 2>&1; "
             f"[ -f {CONTAINER_ENV} ] && . {CONTAINER_ENV}; "
             'export PATH="$HOME/.cargo/bin:$PATH"; export CARGO_NET_OFFLINE=true; '
             f'{cd}{cmd}')
    return f"bash -lc {shlex.quote(inner)}"


def _git_ls(repo: Path) -> list[str]:
    """Tracked + untracked-not-ignored repo-relative names (git ls-files -co --exclude-standard)."""
    p = subprocess.run(["git", "-C", str(repo), "ls-files", "-co", "--exclude-standard", "-z"],
                       capture_output=True)
    if p.returncode != 0:
        raise OSError(f"git ls-files failed rc={p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
    return [n for n in p.stdout.decode("utf-8", "surrogateescape").split(chr(0)) if n]


# Measured per-box platform profiles (gitignored, `.gitignore` `.laiath/platforms/`): a case that derives its
# roofline on the box (`roofline_basis.py --platform <id>`, V21/V22) reads them there, so every ship carries the
# working-tree files of these dirs (V21 2026-12-10: `roofline_basis: no profile .../arc-b390-igpu-box51.json`).
SHIP_EXTRA_DIRS = (".laiath/platforms",)


def _extra_names(repo: Path) -> list[str]:
    """Working-tree files under SHIP_EXTRA_DIRS (ignored or not), repo-relative posix names."""
    base = repo.resolve()
    out: list[str] = []
    for d in SHIP_EXTRA_DIRS:
        if (base / d).is_dir():
            out.extend(_walk(base / d, base))
    return out


def _task_walk(t: Path, repo: Path) -> list[str]:
    """Files under the task dir minus host-side `*.lock` files: validation_status holds an OS byte lock on them
    (`_task_file_lock`, e.g. `.box-sync.<box>.lock` around box-join's sync), which on Windows makes the tar read fail
    with `[Errno 13] Permission denied`; they carry no case input."""
    return [n for n in _walk(t, repo) if not n.endswith(".lock")]


def task_dir_path(repo: Path, task_rel: str) -> Path:
    """The task dir named by the repo-relative `task_rel`, as a path under `repo.resolve()` (names taken relative to
    that root stay repo-relative); ValueError when it lies outside. The one link followed is the repo's own
    `.laiath/tasks`, which a linked worktree has as a symlink to the main checkout's task store
    (docs/architecture/task-isolation-worktree.md): a task dir under it is returned by its unresolved path."""
    root = repo.resolve()
    t = (root / task_rel).resolve()
    try:
        t.relative_to(root)
        return t
    except ValueError:
        pass
    link = root / ".laiath" / "tasks"
    lex = Path(os.path.normpath(root / task_rel))
    try:
        lex.relative_to(link)
        t.relative_to(link.resolve())
    except ValueError:
        raise ValueError(f"LAIATH_TASK_DIR outside the repo: {task_rel}") from None
    return lex


def container_tar_list(repo: Path, task_rel: str = "") -> list[str]:
    """Names shipped in container mode: git files under CONTAINER_ROOTS (no `target` or `.git` path part) plus
    every file under the task dir when given. Sorted, no duplicates."""
    names: set[str] = set()
    for n in _git_ls(repo):
        parts = n.split("/")
        if not n.startswith(CONTAINER_ROOTS) or "target" in parts or ".git" in parts:
            continue
        if (repo / n).exists() or (repo / n).is_symlink():  # a deleted tracked file is not shipped
            names.add(n)
    if task_rel:
        t = task_dir_path(repo, task_rel)
        if t.is_dir():
            names.update(_task_walk(t, repo.resolve()))
    names.update(_extra_names(repo))
    return sorted(names)


def _commit_entries(repo: Path, commit: str) -> dict[str, tuple[str, str]]:
    """name -> (git mode, blob sha) of `commit`'s files under CONTAINER_ROOTS, same `target`/`.git` filter as
    container_tar_list. Submodule entries are skipped."""
    p = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "-z", commit, "--", *CONTAINER_ROOTS],
                       capture_output=True)
    if p.returncode != 0:
        raise OSError(f"git ls-tree failed rc={p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
    out: dict[str, tuple[str, str]] = {}
    for rec in p.stdout.decode("utf-8", "surrogateescape").split(chr(0)):
        if not rec:
            continue
        meta, _, name = rec.partition("\t")
        mode, typ, sha = meta.split()
        parts = name.split("/")
        if typ != "blob" or not name.startswith(CONTAINER_ROOTS) or "target" in parts or ".git" in parts:
            continue
        out[name] = (mode, sha)
    return out


def container_tar_list_base(repo: Path, commit: str, task_rel: str = "") -> tuple[list[str], dict[str, tuple[str, str]]]:
    """Base-tree names: `commit`'s files under CONTAINER_ROOTS plus the working-tree files under the task dir.
    Returns (sorted names, commit entries)."""
    entries = _commit_entries(repo, commit)
    names: set[str] = set(entries)
    if task_rel:
        t = task_dir_path(repo, task_rel)
        if t.is_dir():
            for n in _task_walk(t, repo.resolve()):
                names.add(n)
                entries.pop(n, None)  # task files ship from the working tree
    names.update(_extra_names(repo))
    return sorted(names), entries


def _ssh_argv(ssh: str, box: str, remote_cmd: str) -> list[str]:
    return shlex.split(ssh) + [box, remote_cmd]


# Git-for-Windows (msys) ssh cuts a remote command string near 8186 chars (measured 2026-12-10; the V21 detach
# start script, 8636 chars, ended in `unexpected EOF while looking for matching '`). A longer run step is first
# written to a content-addressed file on the box over stdin, then run by a short `bash <file>` command; the run
# call keeps its own stdin (the liveness sampler payload).
REMOTE_CMD_MAX = 6000
REMOTE_CMD_DIR = "$HOME/.cache/laiath-remote-cmd"


def staged_run(remote_cmd: str) -> tuple[str, str] | None:
    """(upload command, short run command) for a remote command longer than REMOTE_CMD_MAX, else None."""
    if len(remote_cmd) <= REMOTE_CMD_MAX:
        return None
    f = f'"{REMOTE_CMD_DIR}/{hashlib.sha256(remote_cmd.encode("utf-8")).hexdigest()[:20]}.sh"'
    upload = (f'set -e; mkdir -p "{REMOTE_CMD_DIR}"; f={f}; t="$f.$$"; cat > "$t"; mv -f "$t" "$f"')
    return upload, f"bash {f}"


def _ssh_upload(argv: list[str], data: str) -> int:
    """Run an ssh command with `data` on stdin; returns its rc (255 on a spawn error)."""
    try:
        return subprocess.run(argv, input=data.encode("utf-8")).returncode
    except OSError as e:
        print(f"REMOTE-TEST-ERROR spawn {e}", file=sys.stderr)
        return 255


def _ssh(argv: list[str]) -> int:
    """Run an ssh command with inherited stdio; returns its rc.

    A piped stdin (not a terminal) is forwarded to the remote command: this wrapper is a LAIATH_GPU_EXEC target and
    the machine-liveness sampler sends its probe payload (base64 tar) on stdin; DEVNULL dropped it and the box
    answered `gzip: unexpected end of file`. A terminal or a closed stdin stays DEVNULL (ssh never waits on a tty)."""
    try:
        piped = not sys.stdin.isatty()
    except (AttributeError, ValueError):  # stdin closed or replaced
        piped = False
    try:
        return subprocess.run(argv, stdin=None if piped else subprocess.DEVNULL).returncode
    except OSError as e:
        print(f"REMOTE-TEST-ERROR spawn {e}", file=sys.stderr)
        return 255


class _BlobReader:
    """One `git cat-file --batch` for a whole ship: per sha write the request, flush, read the header, read exactly
    `size` bytes plus the LF, before the next request."""

    def __init__(self, repo: Path):
        self.p = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE)

    def read(self, sha: str) -> bytes:
        self.p.stdin.write(sha.encode("ascii") + b"\n")
        self.p.stdin.flush()
        hdr = self.p.stdout.readline().split()
        if len(hdr) == 2 and hdr[1] == b"missing":
            raise OSError(f"blob {sha} missing")
        if len(hdr) != 3 or hdr[1] != b"blob":
            raise OSError(f"cat-file --batch bad header for {sha}: {hdr!r}")
        size = int(hdr[2])
        data = self.p.stdout.read(size)
        if len(data) != size or self.p.stdout.read(1) != b"\n":
            raise OSError(f"cat-file --batch short read for {sha}")
        return data

    def close(self) -> None:
        try:
            self.p.kill()
        except OSError:
            pass
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass
        self.p.wait()


def _ship(argv: list[str], repo: Path, names: list[str], blobs: dict | None = None) -> int:
    """Stream the tar of `names` (repo-relative) into the ssh command's stdin, then the zero-length
    `.laiath-ship-complete` member the ship body requires. A name in `blobs` (name -> (git mode, blob sha)) is read
    from the git object store (one `cat-file --batch`), not the working tree (LF bytes, git mode, symlink). Any
    error (incl. a failed git call) kills ssh, prints `REMOTE-TEST-ERROR ship <e>` and returns 255."""
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE)
    except OSError as e:
        print(f"REMOTE-TEST-ERROR spawn {e}", file=sys.stderr)
        return 255
    reader = None
    ok = False
    try:
        if blobs:
            reader = _BlobReader(repo)
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
            for n in names:
                if blobs and n in blobs:
                    mode, sha = blobs[n]
                    data = reader.read(sha)
                    ti = tarfile.TarInfo(n)
                    ti.mtime = int(time.time())
                    if mode == "120000":
                        ti.type = tarfile.SYMTYPE
                        ti.linkname = data.decode("utf-8", "surrogateescape")
                        ti.mode = 0o777
                        tf.addfile(ti)
                    else:
                        ti.size = len(data)
                        ti.mode = 0o755 if mode == "100755" else 0o644
                        tf.addfile(ti, io.BytesIO(data))
                    continue
                ti = tf.gettarinfo(str(repo / n), arcname=n)
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                if ti.isreg():
                    with open(repo / n, "rb") as fh:
                        tf.addfile(ti, fh)
                else:
                    tf.addfile(ti)
            done = tarfile.TarInfo(SHIP_COMPLETE)
            done.mtime = int(time.time())
            tf.addfile(done)
        ok = True
    except Exception as e:  # every failure: the ship is not complete, so no SYNCED
        print(f"REMOTE-TEST-ERROR ship {e}", file=sys.stderr)
        try:
            proc.kill()
        except OSError:
            pass
    finally:
        if reader is not None:
            reader.close()
        try:
            proc.stdin.close()
        except Exception:
            pass
    rc = proc.wait()
    return rc if ok else 255


def _git_out(repo: Path, *a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), "-c", "core.quotepath=off", *a], capture_output=True)


def _rev(repo: Path, spec: str) -> str:
    """`git rev-parse --verify <spec>` ('' on failure)."""
    p = _git_out(repo, "rev-parse", "--verify", spec)
    return p.stdout.decode("utf-8", "replace").strip() if p.returncode == 0 else ""


def _untracked_in_snapshot(repo: Path, commit: str, names: list[str]) -> list[str]:
    """The names of `names` (reported by `git diff <commit>`) that are NOT a real difference: absent from the real
    index and either a gitlink of `commit` (never shipped) or a working-tree file whose hash-object equals the
    commit blob (a `git add -A` snapshot holds untracked files the real index does not)."""
    p = _git_out(repo, "ls-files", "-z", "--", *CONTAINER_ROOTS)
    if p.returncode != 0:
        return []
    real = set(p.stdout.decode("utf-8", "surrogateescape").split(chr(0)))
    cand = [n for n in names if n not in real]
    if not cand:
        return []
    p = _git_out(repo, "ls-tree", "-r", "-z", commit, "--", *CONTAINER_ROOTS)
    if p.returncode != 0:
        return []
    tree: dict[str, tuple[str, str]] = {}
    for rec in p.stdout.decode("utf-8", "surrogateescape").split(chr(0)):
        meta, _, name = rec.partition("\t")
        if name:
            mode, _typ, sha = meta.split()
            tree[name] = (mode, sha)
    benign: list[str] = []
    for n in cand:
        e = tree.get(n)
        if e is None:
            continue
        if e[0] == "160000":
            benign.append(n)
        elif (repo / n).is_file() and not (repo / n).is_symlink():
            h = _git_out(repo, "hash-object", f"--path={n}", "--", n)
            if h.returncode == 0 and h.stdout.decode("ascii", "replace").strip() == e[1]:
                benign.append(n)
    return benign


def _sync_check(repo: Path, commit: str, env=None) -> str:
    """'' when the tracked files this ship sends (CONTAINER_ROOTS of the working tree) equal `commit`'s, else the
    refusal reason. `commit` is HEAD or validation_status's snapshot commit of the dirty working tree; either way a
    `SYNCED <commit>` line then names exactly the shipped content. `commit` is resolved with
    `git rev-parse --verify <c>^{commit}` (the caller prints the 40-hex value). A name that `git diff <commit>`
    reports but the real index does not hold (an untracked file or nested repo of a `git add -A` snapshot) is not a
    difference when it is a gitlink of the commit or its working-tree bytes equal the commit blob; any other
    difference is `tree-dirty`. A LAIATH_SYNC_TREE=base commit passes only on the same terms unless the caller ships
    the commit's blobs (`--sync` with LAIATH_SYNC_TREE=base in `--workdir` mode: the tree-dirty comparison is
    skipped, only the commit must exist; `--container` + base is refused `base-needs-workdir` by the caller)."""
    if not commit:
        return "commit-missing"
    full = _rev(repo, f"{commit}^{{commit}}")
    if not full:
        return f"commit-unknown {commit}"
    if (env or {}).get("LAIATH_SYNC_TREE", "").strip() == "base":
        return ""
    p = _git_out(repo, "diff", "--name-only", "-z", "--ignore-submodules=dirty", full, "--", *CONTAINER_ROOTS)
    if p.returncode != 0:
        return f"status-failed {p.stderr.decode('utf-8', 'replace').strip()[:200]}"
    names = [n for n in p.stdout.decode("utf-8", "surrogateescape").split(chr(0)) if n]
    if names:
        benign = set(_untracked_in_snapshot(repo, full, names))
        names = [n for n in names if n not in benign]
    if names:
        return f"tree-dirty: {names[0]} differs from {commit[:12]}"
    return ""


def _task_index_blobs(repo: Path, task_rel: str, names: list[str], have: dict) -> dict[str, tuple[str, str]]:
    """Task-dir names that are tracked and unchanged against the index ship the index blob; a modified or untracked
    task file ships working-tree bytes (RT-70: the task dir is not part of the synced commit)."""
    prefix = os.path.normpath(task_rel).replace(os.sep, "/").rstrip("/") + "/"
    tnames = [n for n in names if n.startswith(prefix) and n not in have]
    if not tnames:
        return {}
    p = _git_out(repo, "ls-files", "-s", "-z", "--", prefix)
    if p.returncode != 0:
        raise OSError(f"git ls-files -s failed rc={p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
    staged: dict[str, tuple[str, str]] = {}
    for rec in p.stdout.decode("utf-8", "surrogateescape").split(chr(0)):
        meta, _, name = rec.partition("\t")
        if name:
            mode, sha, stage = meta.split()
            if stage == "0" and mode in ("100644", "100755", "120000"):
                staged[name] = (mode, sha)
    p = _git_out(repo, "diff-files", "--name-only", "-z", "--", prefix)
    if p.returncode != 0:
        raise OSError(f"git diff-files failed rc={p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
    modified = set(p.stdout.decode("utf-8", "surrogateescape").split(chr(0)))
    return {n: staged[n] for n in tnames if n in staged and n not in modified}


def _index_blobs(repo: Path, names: list[str]) -> dict[str, tuple[str, str]]:
    """Plain (non --sync) ship: every name in `names` that is tracked and whose working-tree content equals the
    index ships the index blob (LF bytes, git mode, symlink), as a --sync ship of the same tree does. Working-tree
    bytes under core.autocrlf=true are CRLF: shipping them into a synced workdir rewrote every text file, dropped
    `.synced_commit` and made cargo rebuild everything (a case's STAMP-CHECK after `missing`). A modified or
    untracked name ships working-tree bytes."""
    if not names:
        return {}
    p = _git_out(repo, "ls-files", "-s", "-z", "--", *CONTAINER_ROOTS)
    if p.returncode != 0:
        raise OSError(f"git ls-files -s failed rc={p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
    staged: dict[str, tuple[str, str]] = {}
    for rec in p.stdout.decode("utf-8", "surrogateescape").split(chr(0)):
        meta, _, name = rec.partition("\t")
        if name:
            mode, sha, stage = meta.split()
            if stage == "0" and mode in ("100644", "100755", "120000"):
                staged[name] = (mode, sha)
    # `git diff` (not diff-files) compares content, so a stat-only change is not reported as modified
    p = _git_out(repo, "diff", "--name-only", "-z", "--ignore-submodules=all", "--", *CONTAINER_ROOTS)
    if p.returncode != 0:
        raise OSError(f"git diff failed rc={p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
    modified = set(p.stdout.decode("utf-8", "surrogateescape").split(chr(0)))
    return {n: staged[n] for n in names if n in staged and n not in modified}


def _sync_blobs(repo: Path, commit: str, task_rel: str, names: list[str],
                entries: dict | None = None) -> dict[str, tuple[str, str]]:
    """Every name that ships from git objects in a sync: `entries` (base mode: the commit's files) or, in HEAD mode,
    the commit's files that are in `names`; plus the index blobs of unchanged tracked task files."""
    if entries is None:
        wanted = set(names)
        entries = {n: e for n, e in _commit_entries(repo, commit).items() if n in wanted}
    blobs = dict(entries)
    if task_rel:
        blobs.update(_task_index_blobs(repo, task_rel, names, blobs))
    return blobs


def _remote_home(ssh: str, box: str) -> str:
    """The ssh user's $HOME on the box ('' on failure)."""
    try:
        p = subprocess.run(_ssh_argv(ssh, box, 'printf %s "$HOME"'), capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    out = p.stdout.strip()
    return out if p.returncode == 0 and out.startswith("/") else ""


def _main_container(args: argparse.Namespace, repo: Path, env) -> int:
    task_rel = (env.get("LAIATH_TASK_DIR") or "").strip()
    commit = (env.get("LAIATH_SYNC_COMMIT") or "").strip()
    if task_rel and (Path(task_rel).is_absolute() or task_rel.startswith(("/", chr(92)))):
        print("remote_test: LAIATH_TASK_DIR must be repo-relative", file=sys.stderr)
        return 1
    base = bool(args.sync) and (env.get("LAIATH_SYNC_TREE") or "").strip() == "base"
    if base and args.container is not None:
        print("remote_test: base-needs-workdir (LAIATH_SYNC_TREE=base ships to <workdir>.base; use --workdir)",
              file=sys.stderr)
        return 1
    entries = None
    full = commit
    if args.sync:
        why = _sync_check(repo, commit, env)
        if why:
            print(f"remote_test: {why}", file=sys.stderr)
            return 1
        full = _rev(repo, f"{commit}^{{commit}}") or commit
        args.cmd = [env.get("LAIATH_CASE_CMD") or "true"]
    try:
        if base:
            names, entries = container_tar_list_base(repo, full, task_rel)
        else:
            names = container_tar_list(repo, task_rel)
    except (OSError, ValueError) as e:
        print(f"remote_test: {e}", file=sys.stderr)
        return 1
    wd = getattr(args, "workdir", None)
    exec_dir = CONTAINER_WORKDIR
    if wd:
        if not args.dry_run and _dir_expr(wd).startswith('"$HOME'):
            home = _remote_home(args.ssh, args.box)
            if not home:
                print("REMOTE-TEST-ERROR resolve-home", flush=True)
                return 255
            args.workdir = wd = home + wd.replace("~", "$HOME", 1)[len("$HOME"):]
        if base:  # after the $HOME resolution and the trailing-slash strip: `/x/` -> `/x.base`
            if not wd.rstrip("/"):
                print("remote_test: --workdir / has no .base dir", file=sys.stderr)
                return 1
            args.workdir = wd = wd.rstrip("/") + ".base"
        exec_dir = wd
    args.no_ship = (not args.sync) and env.get("LAIATH_GPU_NO_SHIP") == "1"
    args.stamp_sha = full if args.sync else None
    steps = compose(args, "")
    staged = staged_run(steps["run"])
    if staged:
        steps["upload"], steps["run_long"], steps["run"] = staged[0], steps["run"], staged[1]
    argvs = {k: _ssh_argv(args.ssh, args.box, steps[k]) for k in ("ship", "run")}
    if staged:
        argvs["upload"] = _ssh_argv(args.ssh, args.box, steps["upload"])

    def run_step() -> int:
        if staged and _ssh_upload(argvs["upload"], steps["run_long"]) != 0:
            print("REMOTE-TEST-ERROR upload", flush=True)
            return 255
        return _ssh(argvs["run"])

    label = f"workdir={wd}" if wd else f"container={args.container}"
    ctree = (_rev(repo, f"{full}^{{tree}}") if args.sync else "")
    print(f"REMOTE-TEST box={args.box} {label} tree={tree_hash(names)}"
          f"{' commit-tree=' + ctree if ctree else ''}{' tree=base' if base else ''}", flush=True)
    if args.dry_run:
        for k in ("ship", "upload", "run"):
            if k in argvs:
                print(f"SSH-{k.upper()} {shlex.join(argvs[k])}")
        for n in names:
            print(f"TAR {n}")
        if args.sync:
            print(f"EXEC cd '{exec_dir}' && {env.get('LAIATH_CASE_CMD') or ''}", flush=True)
        return 0
    if args.no_ship:
        print("SHIP-SKIPPED no-ship-env", flush=True)
        rc = run_step()
        if rc == 255:
            print("REMOTE-TEST-ERROR run", flush=True)
        return rc
    if args.sync:
        try:
            blobs = _sync_blobs(repo, full, task_rel, names, entries)
        except Exception as e:  # a failed git read is a failed ship, never SYNCED
            print(f"REMOTE-TEST-ERROR ship {e}", file=sys.stderr)
            print("REMOTE-TEST-ERROR ship", flush=True)
            return 255
        shipped = _ship(argvs["ship"], repo, names, blobs)
    else:
        try:
            blobs = _sync_blobs(repo, "", task_rel, names, _index_blobs(repo, names))
        except Exception as e:  # a failed git read is a failed ship
            print(f"REMOTE-TEST-ERROR ship {e}", file=sys.stderr)
            print("REMOTE-TEST-ERROR ship", flush=True)
            return 255
        shipped = _ship(argvs["ship"], repo, names, blobs)
    if shipped != 0:
        print("REMOTE-TEST-ERROR ship", flush=True)
        return 255
    if args.sync:
        print(f"SYNCED {full}")
        print(f"EXEC cd '{exec_dir}' && {env.get('LAIATH_CASE_CMD') or ''}")
        print(f"STAMP {exec_dir}/.synced_commit", flush=True)
        return 0
    rc = run_step()
    if rc == 255:
        print("REMOTE-TEST-ERROR run", flush=True)
    return rc


def main(argv: list[str] | None = None, repo: Path | None = None, env: dict | None = None) -> int:
    repo = repo or REPO_ROOT
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=True)
    ap.add_argument("--box", required=True, help="ssh target, user@host")
    ap.add_argument("--image", help="container image on the box; omit to run in the box shell")
    ap.add_argument("--gpu", action="store_true", help="pass /dev/dri into the container (needs --image)")
    ap.add_argument("--cache", help="cargo cache dir on the box (default $HOME/.laiath-linux-build-cargo)")
    ap.add_argument("--online", action="store_true", help="allow network (default: offline)")
    ap.add_argument("--container", help="name of a RUNNING container on the box to docker-exec into (explicit, no default)")
    ap.add_argument("--workdir", help="bare-box mode (no docker): ship into this dir on the box shell "
                    "(use one per task, e.g. /home/<user>/laiath-<task-short>)")
    ap.add_argument("--sync", action="store_true",
                    help="LAIATH_GPU_SYNC mode (needs --container or --workdir): ship, print SYNCED <sha> and EXEC lines")
    ap.add_argument("--ssh", default="ssh", help="ssh command prefix (default: ssh)")
    ap.add_argument("--dry-run", action="store_true", help="print the ssh lines and the tar list, run nothing")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- <command...>")
    args = ap.parse_args(argv)
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    if args.container is not None and not args.container.strip():
        ap.error("--container needs a container name")
    if args.workdir is not None and not args.workdir.strip():
        ap.error("--workdir needs a directory")
    if args.workdir is not None and args.container is not None:
        ap.error("--workdir excludes --container")
    if args.workdir is not None:
        args.workdir = posix_workdir(args.workdir, env)
        if _DRIVE_RE.match(args.workdir):
            ap.error(f"--workdir {args.workdir}: windows-path-workdir (the box is POSIX; Git Bash rewrote the path: "
                     "set MSYS_NO_PATHCONV=1 or write it as //home/...)")
    if args.sync and args.container is None and args.workdir is None:
        ap.error("--sync needs --container or --workdir")
    if args.container is not None or args.workdir is not None:
        mode = "--container" if args.container is not None else "--workdir"
        bad = [f for f, v in (("--image", args.image), ("--gpu", args.gpu), ("--cache", args.cache),
                              ("--online", args.online)) if v]
        if bad:
            ap.error(f"{mode} excludes {' '.join(bad)}")
    if args.sync:
        if args.cmd:
            ap.error("--sync takes no command (it reads LAIATH_CASE_CMD)")
        args.cmd = ["true"]
    elif not args.cmd:
        ap.error("no command: pass it after `--`")
    if args.gpu and not args.image:
        ap.error("--gpu needs --image")
    if args.container is not None or args.workdir is not None:
        return _main_container(args, repo, env)

    names, side = tar_list(repo)
    remote_dir = f"/tmp/remote-test-{uuid.uuid4().hex[:10]}"
    steps = compose(args, remote_dir)
    argvs = {k: _ssh_argv(args.ssh, args.box, v) for k, v in steps.items()}
    print(f"REMOTE-TEST box={args.box} image={args.image or 'none'} tree={tree_hash(names)} side={len(side)}",
          flush=True)
    if args.dry_run:
        for k in ("ship", "run", "clean"):
            print(f"SSH-{k.upper()} {shlex.join(argvs[k])}")
        for n in names:
            print(f"TAR {n}")
        return 0

    try:
        if _ship(argvs["ship"], repo, names) != 0:
            print("REMOTE-TEST-ERROR ship", flush=True)
            return 255
        staged = staged_run(steps["run"])
        if staged:
            if _ssh_upload(_ssh_argv(args.ssh, args.box, staged[0]), steps["run"]) != 0:
                print("REMOTE-TEST-ERROR upload", flush=True)
                return 255
            argvs["run"] = _ssh_argv(args.ssh, args.box, staged[1])
        rc = _ssh(argvs["run"])
        if rc == 255:
            print("REMOTE-TEST-ERROR run", flush=True)
        return rc
    finally:
        _ssh(argvs["clean"])


if __name__ == "__main__":
    sys.exit(main())
