#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Model-source intake for a pr-review task: URL rewrite and fetch layer (WP6a).

Stdlib only. WP6b adds the `intake` and `check` subcommands to `_build_parser`.

Public surface (tests import it):
    endpoint(env=None)                    -> env HF_ENDPOINT, else worktree.yaml hf_endpoint, else public; no trailing slash
    parse_source(given, ep)               -> dict(kind, repo, revision, file, mirror_url)
    mirror_url(url, ep)                   -> URL with an HF host rewritten to the endpoint
    resolve_url(ep, repo, rev, file)      -> <ep>/<repo>/resolve/<rev>/<file>
    make_opener(ep, env=None, git=None)   -> urllib opener (UA header, proxy, redirects)
    list_tree(ep, repo, rev, opener)      -> [{"path", "size", "type"}, ...]
    fetch(url, opener, dest=None, resume=False) -> bytes | Path
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import laiath_resolve
from common.secure_url import InsecureRedirect, require_secure_url, secure_opener
from model_intake import IntakeError, _require_gguf, pick_gguf, sha256_file

DEFAULT_ENDPOINT = "https://huggingface.co"
_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "laiath.model-source/v1"
RECORD = "model-source.json"
MAX_CONFIG = 1048576
HASH_CAP = 2 * 1024 * 1024 * 1024
_SHARD = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
_SHARD1 = re.compile(r"-00001-of-\d{5}\.gguf$", re.I)
HF_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}
TIMEOUT = 60
USER_AGENT = "Mozilla/5.0"
_BARE_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")


class FetchError(Exception):
    def __init__(self, status, kind, detail):
        super().__init__(f"{kind} {status if status is not None else '-'}: {detail}")
        self.status = status
        self.kind = kind
        self.detail = detail


def endpoint(env=None, root=None) -> str:
    env = os.environ if env is None else env
    ep = laiath_resolve.hf_endpoint(_ROOT if root is None else root, env).strip().rstrip("/")
    if not ep:
        return DEFAULT_ENDPOINT
    try:
        require_secure_url(ep)
    except ValueError as e:
        raise FetchError(None, "bad-endpoint", f"HF_ENDPOINT {ep!r} must be https:// ({e})")
    return ep


def _ep_parts(ep: str):
    u = urllib.parse.urlsplit(ep)
    return u.scheme, u.netloc


def mirror_url(url: str, ep: str) -> str:
    """Rewrite an HF host to the endpoint scheme+host; other URLs are unchanged."""
    if "://" not in url:
        if _BARE_REPO.match(url) and not os.path.exists(url):
            return f"{ep}/{url}"
        return url
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower()
    if host in HF_HOSTS:
        scheme, netloc = _ep_parts(ep)
        require_secure_url(f"{scheme}://{netloc}/")  # a mirror rewrite never downgrades to plain http
        return urllib.parse.urlunsplit((scheme, netloc, u.path, u.query, u.fragment))
    return url


def resolve_url(ep: str, repo: str, rev: str, file: str) -> str:
    return f"{ep}/{repo}/resolve/{rev}/{urllib.parse.quote(file)}"


def parse_source(given: str, ep: str) -> dict:
    """Classify a user-given model source. Pure (no network)."""
    out = {"kind": None, "repo": None, "revision": "main", "file": None, "mirror_url": None}
    if "://" not in given:
        p = Path(given)
        if p.is_dir():
            out["kind"] = "local-dir"
            return out
        if p.is_file() or given.lower().endswith(".gguf"):
            out["kind"] = "local-gguf"
            return out
        if _BARE_REPO.match(given):
            parts = given.split("/")
            out.update(kind="hf", repo="/".join(parts), mirror_url=mirror_url(given, ep))
            return out
        raise ValueError(f"unrecognised model source: {given}")
    u = urllib.parse.urlsplit(given)
    host = (u.hostname or "").lower()
    _, ep_netloc = _ep_parts(ep)
    if host in HF_HOSTS or u.netloc.lower() == ep_netloc.lower():
        parts = [x for x in u.path.split("/") if x]
        if len(parts) < 2:
            raise ValueError(f"no <org>/<repo> in URL path: {given}")
        out["kind"] = "hf"
        out["repo"] = f"{parts[0]}/{parts[1]}"
        if len(parts) > 3 and parts[2] in ("tree", "blob", "resolve"):
            out["revision"] = urllib.parse.unquote(parts[3])
            if parts[2] in ("blob", "resolve") and len(parts) > 4:
                out["file"] = urllib.parse.unquote("/".join(parts[4:]))
        out["mirror_url"] = mirror_url(given, ep)
        return out
    if u.path.lower().endswith(".gguf"):
        out["kind"] = "url-gguf"
        out["file"] = urllib.parse.unquote(u.path.rsplit("/", 1)[-1])
        return out
    raise ValueError(f"not a Hugging Face URL and not a .gguf URL: {given}")


def _git_proxy(ep: str) -> str:
    try:
        r = subprocess.run(
            ["git", "config", "--get-urlmatch", "http.proxy", ep],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def make_opener(ep: str, env=None, git=None):
    """Opener with User-Agent, redirects followed, env proxy first, else git URL-matched proxy.

    `git` is a callable(ep) -> proxy string ("" = none); default runs
    `git config --get-urlmatch http.proxy <ep>`.
    """
    env = os.environ if env is None else env
    git = _git_proxy if git is None else git
    env_proxy = env.get("HTTPS_PROXY") or env.get("https_proxy")
    handlers = []
    if env_proxy:
        http_p = env.get("HTTP_PROXY") or env.get("http_proxy") or env_proxy
        handlers.append(urllib.request.ProxyHandler({"https": env_proxy, "http": http_p}))
    else:
        gp = (git(ep) or "").strip()
        if gp:
            handlers.append(urllib.request.ProxyHandler({"https": gp, "http": gp}))
    opener = secure_opener(*handlers)
    opener.addheaders = [("User-Agent", USER_AGENT)]
    return opener


def _open(opener, url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        return opener.open(req, timeout=TIMEOUT)
    except urllib.error.HTTPError as e:
        raise FetchError(e.code, "http", f"{url}: {e.reason}") from None
    except InsecureRedirect as e:
        raise FetchError(None, "bad-redirect", f"{url}: {e.reason}") from None
    except (urllib.error.URLError, OSError) as e:
        raise FetchError(None, "network", f"{url}: {e}") from None


def list_tree(ep: str, repo: str, rev: str, opener) -> list:
    url = f"{ep}/api/models/{repo}/tree/{rev}?recursive=true"
    with _open(opener, url) as r:
        data = json.loads(r.read().decode("utf-8"))
    return [
        {"path": e.get("path"), "size": e.get("size", 0), "type": e.get("type")}
        for e in data
    ]


def fetch(url: str, opener, dest=None, resume: bool = False):
    """GET `url`. Without `dest` return the bytes; with `dest` write it and return the Path.

    resume=True: stream to `<dest>.part`, continue with `Range: bytes=<size>-` when a
    `.part` exists, rename on completion.
    """
    if dest is None:
        with _open(opener, url) as r:
            try:
                return r.read()
            except OSError as e:
                raise FetchError(None, "network", f"{url}: {e}") from None
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        data = fetch(url, opener)
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        return dest
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    try:
        resp = _open(opener, url, headers)
    except FetchError as e:
        if e.status == 416 and have:  # .part already holds the whole file
            os.replace(part, dest)
            return dest
        raise
    with resp:
        mode = "ab" if have and getattr(resp, "status", 200) == 206 else "wb"
        try:
            with open(part, mode) as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        except OSError as e:
            raise FetchError(None, "network", f"{url}: {e}") from None
    os.replace(part, dest)
    return dest


class _BadJson(Exception):
    pass


class _Fail(Exception):
    """A non-fetch intake failure (exit 2) with a one-line reason."""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def default_model_dir(env=None) -> Path:
    env = os.environ if env is None else env
    d = env.get("LAIATH_MODEL_DIR")
    if d:
        return Path(d)
    return Path.home() / "laiath-models"


def _is_mmproj(path: str) -> bool:
    return path.rsplit("/", 1)[-1].lower().startswith("mmproj-")


def _units(tree) -> list:
    """GGUF candidates of a repo listing: one unit per file, a split quant is ONE unit."""
    groups = {}
    for e in tree:
        p = e.get("path") or ""
        if e.get("type") not in (None, "file") or not p.lower().endswith(".gguf") or _is_mmproj(p):
            continue
        key = _SHARD.sub(".gguf", p) if _SHARD.search(p) else p
        groups.setdefault(key, []).append({"name": p, "size": int(e.get("size") or 0)})
    units = []
    for key in sorted(groups):
        files = sorted(groups[key], key=lambda s: s["name"])
        first = next((s for s in files if _SHARD1.search(s["name"])), files[0])
        files = [first] + [s for s in files if s is not first]
        units.append({
            "name": first["name"],
            "size": sum(s["size"] for s in files),
            "files": files,
            "sharded": bool(_SHARD.search(first["name"])),
        })
    return units


def choose_gguf(entries, wanted=()):
    """Pick the GGUF candidate: `wanted` names, else the only one, else Q4_K_M, else the smallest.

    `entries`: dicts with "name", "size" and optionally "files" ([{"name", ...}] of a split quant).
    Returns (name, reason); (None, reason) when nothing can be chosen. Never asks.
    """
    cands = [e for e in entries if not _is_mmproj(e["name"])]
    if not cands:
        return None, "no gguf candidate"
    if wanted:
        for w in wanted:
            for e in cands:
                names = [e["name"]] + [f["name"] for f in e.get("files") or []]
                if w in names or any(n.rsplit("/", 1)[-1] == w for n in names):
                    return e["name"], f"--gguf-file {w}"
        return None, "no --gguf-file match: " + ", ".join(wanted)
    if len(cands) == 1:
        return cands[0]["name"], "only gguf in repo"
    q4 = [e for e in cands if "q4_k_m" in e["name"].lower()]
    if q4:
        return min(q4, key=lambda e: e["size"])["name"], f"Q4_K_M rule ({len(cands)} candidates)"
    return min(cands, key=lambda e: e["size"])["name"], f"smallest of {len(cands)} candidates"


def local_candidates(model_dir, repo) -> list:
    """`*.gguf` under `model_dir` whose path contains the repo name stem (`-GGUF` stripped)."""
    root = Path(model_dir)
    stem = (repo or "").rsplit("/", 1)[-1].lower()
    if stem.endswith("-gguf"):
        stem = stem[: -len("-gguf")]
    if not stem or not root.is_dir():
        return []
    return [
        p.as_posix() for p in sorted(root.rglob("*.gguf"))
        if p.is_file() and not p.name.lower().startswith("mmproj-") and stem in p.as_posix().lower()
    ]


def _load_record(task_dir: Path) -> dict:
    p = task_dir / RECORD
    if not p.is_file():
        return {"schema": SCHEMA, "endpoint": "", "models": [], "failures": [], "updated_ts": ""}
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec.setdefault("models", [])
    rec.setdefault("failures", [])
    return rec


def _save_record(task_dir: Path, rec: dict, ep: str) -> None:
    rec["schema"] = SCHEMA
    rec["endpoint"] = ep
    rec["updated_ts"] = _now()
    p = task_dir / RECORD
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _save_config(tmp: Path, name: str, fname: str, data: bytes, url: str) -> dict:
    try:
        json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise _BadJson(fname) from None
    (tmp / fname).write_bytes(data)
    return {
        "name": fname,
        "path": f"model-source/{name}/{fname}",
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "url": url,
    }


def _download(url: str, dest: Path, size, opener) -> None:
    if dest.is_file() and (size is None or dest.stat().st_size == size):
        return
    fetch(url, opener, dest=dest, resume=True)


def _gguf_rec(path: Path, source: str, reason: str, shards=None) -> dict:
    _require_gguf(path)
    st = path.stat()
    rec = {
        "path": path.as_posix(),
        "sha256": sha256_file(path) if st.st_size <= HASH_CAP else None,
        "bytes": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "source": source,
        "reason": reason,
    }
    if shards:
        rec["shards"] = [Path(s).as_posix() for s in shards]
    return rec


def _gguf_from_arg(gguf: str, name: str, mdir: Path, ep: str, download: bool, opener):
    if "://" in gguf:
        u = urllib.parse.urlsplit(mirror_url(gguf, ep))
        url = urllib.parse.urlunsplit((u.scheme, u.netloc, u.path.replace("/blob/", "/resolve/", 1), u.query, ""))
        fname = urllib.parse.unquote(u.path.rsplit("/", 1)[-1])
        if not fname.lower().endswith(".gguf"):
            raise _Fail(f"--gguf url is not a .gguf file: {gguf}")
        if not download:
            return None
        dest = mdir / name / fname
        _download(url, dest, None, opener)
        return _gguf_rec(dest, url, "--gguf url")
    p = Path(gguf)
    if p.is_dir():
        f = pick_gguf(p)
        if f is None:
            raise _Fail(f"no gguf in directory: {gguf}")
        p = f
    return _gguf_rec(p.resolve(), str(gguf), "--gguf path")


def _build_entry(tmp, name, parsed, given, gguf, gguf_files, download, env, ep, opener) -> dict:
    kind = parsed["kind"]
    mdir = default_model_dir(env)
    entry = {
        "name": name, "given": given, "kind": kind, "repo": parsed["repo"],
        "revision": parsed["revision"], "mirror_url": parsed["mirror_url"],
        "gguf_repo": False, "configs": [], "gguf": None,
        "gguf_candidates": [], "gguf_local_candidates": [], "needs": [],
    }
    if kind == "hf":
        repo, rev = parsed["repo"], parsed["revision"]
        tree = list_tree(ep, repo, rev, opener)
        cfgs = sorted(
            (e for e in tree
             if e.get("type") in (None, "file") and "/" not in (e.get("path") or "/")
             and e["path"].lower().endswith(".json") and (e.get("size") or 0) <= MAX_CONFIG),
            key=lambda e: e["path"],
        )
        for e in cfgs:
            url = resolve_url(ep, repo, rev, e["path"])
            entry["configs"].append(_save_config(tmp, name, e["path"], fetch(url, opener), url))
        units = _units(tree)
        entry["gguf_repo"] = bool(units)
        entry["gguf_candidates"] = [
            {"name": u["name"], "size": u["size"], "url": resolve_url(ep, repo, rev, u["name"])} for u in units
        ]
        wanted = list(gguf_files)
        if not wanted and parsed["file"] and parsed["file"].lower().endswith(".gguf"):
            wanted = [parsed["file"]]
        if gguf:
            entry["gguf"] = _gguf_from_arg(gguf, name, mdir, ep, download, opener)
        elif units:
            chosen, reason = choose_gguf(units, wanted)
            if chosen is None:
                raise _Fail(reason)
            unit = next(u for u in units if u["name"] == chosen)
            if download:
                root = mdir / repo.rsplit("/", 1)[-1]
                paths = []
                for f in unit["files"]:
                    dest = root / f["name"]
                    _download(resolve_url(ep, repo, rev, f["name"]), dest, f["size"], opener)
                    paths.append(dest)
                entry["gguf"] = _gguf_rec(
                    paths[0], resolve_url(ep, repo, rev, unit["name"]), reason,
                    paths if unit["sharded"] else None,
                )
        else:
            entry["needs"].append("gguf-source")
            entry["gguf_local_candidates"] = local_candidates(mdir, repo)
        return entry
    if kind == "url-gguf":
        entry["gguf"] = _gguf_from_arg(gguf or given, name, mdir, ep, download, opener)
        base = None
    else:
        src = Path(given)
        base = src if kind == "local-dir" else src.parent
        if gguf:
            entry["gguf"] = _gguf_from_arg(gguf, name, mdir, ep, download, opener)
        elif kind == "local-gguf":
            entry["gguf"] = _gguf_rec(src.resolve(), given, "local gguf")
        else:
            f = pick_gguf(src)
            if f is not None:
                entry["gguf"] = _gguf_rec(f.resolve(), str(f), "directory gguf")
            else:
                entry["needs"].append("gguf-source")
                entry["gguf_local_candidates"] = local_candidates(mdir, src.name)
    if base is not None:
        for p in sorted(base.glob("*.json")):
            if p.is_file() and p.stat().st_size <= MAX_CONFIG:
                entry["configs"].append(_save_config(tmp, name, p.name, p.read_bytes(), str(p)))
    if not entry["configs"]:
        entry["needs"].append("config-source")
    return entry


def _safe_name(s: str) -> str:
    return re.sub(r"[^\w.-]", "_", s) or "model"


def _default_name(parsed: dict, given: str) -> str:
    if parsed["repo"]:
        return parsed["repo"].rsplit("/", 1)[-1]
    p = Path(urllib.parse.urlsplit(given).path if "://" in given else given)
    return p.stem if p.suffix.lower() == ".gguf" else p.name


def _record_failure(task_dir: Path, ep: str, name: str, given: str, err: FetchError) -> None:
    rec = _load_record(task_dir)
    rec["failures"] = [f for f in rec["failures"] if f.get("name") != name] + [{
        "name": name, "given": given, "status": err.status, "kind": err.kind,
        "detail": err.detail, "ts": _now(),
    }]
    _save_record(task_dir, rec, ep)


def intake(task_dir, given, name=None, gguf=None, gguf_files=(), download=True, env=None, opener=None):
    """Record one model source in `<task_dir>/model-source.json`; prints the MODEL-SOURCE lines.

    Returns (rc, entry): 0 ok, 3 a `needs` item remains (entry written), 2 failure (entry None, no
    model entry and no config file written; a fetch failure adds a `failures` row).
    """
    env = os.environ if env is None else env
    task_dir = Path(task_dir)
    try:
        ep = endpoint(env)
    except FetchError as e:
        print(f"MODEL-SOURCE-FAIL {e}", file=sys.stderr)
        return 2, None
    if "://" not in given and given.lower().endswith(".json") and not Path(given).is_dir():
        print(
            f"MODEL-SOURCE-USE-ADD-CONFIG {given}: a config file; record it with "
            f"model_source.py add-config <task> <name> {given}",
            file=sys.stderr,
        )
        return 2, None
    try:
        parsed = parse_source(given, ep)
    except ValueError as e:
        print(f"MODEL-SOURCE-FETCH-FAIL {given} - {e}")
        return 2, None
    name = _safe_name(name or _default_name(parsed, given))
    if opener is None:
        opener = make_opener(ep, env)
    ms_dir = task_dir / "model-source"
    tmp = ms_dir / f".tmp-{name}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        entry = _build_entry(tmp, name, parsed, given, gguf, tuple(gguf_files), download, env, ep, opener)
    except FetchError as e:
        head = e.detail.split(": ", 1)[0]
        url = head if "://" in head else given
        print(f"MODEL-SOURCE-FETCH-FAIL {url} {e.status if e.status is not None else '-'} {e.detail}")
        _record_failure(task_dir, ep, name, given, e)
        return 2, None
    except _BadJson as e:
        print(f"MODEL-SOURCE-BAD-JSON {e}")
        return 2, None
    except (IntakeError, _Fail) as e:
        print(f"MODEL-SOURCE-FETCH-FAIL {given} - {e}")
        return 2, None
    else:
        final = ms_dir / name
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        rec = _load_record(task_dir)
        models = rec["models"]
        idx = next((i for i, m in enumerate(models) if m.get("name") == name), None)
        if idx is None:
            models.append(entry)
        else:
            models[idx] = entry
        rec["failures"] = [f for f in rec["failures"] if f.get("name") != name]
        _save_record(task_dir, rec, ep)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            ms_dir.rmdir()  # only when empty (a failed first intake)
        except OSError:
            pass
    if entry["needs"]:
        for n in entry["needs"]:
            print(f"MODEL-SOURCE-NEED {name} {n}")
        for c in entry["gguf_local_candidates"]:
            print(f"MODEL-SOURCE-CANDIDATE {c}")
        return 3, entry
    g = entry["gguf"]["path"] if entry["gguf"] else "none"
    print(f"MODEL-SOURCE ok name={name} configs={len(entry['configs'])} gguf={g}")
    return 0, entry


def _config_files(source: str, ep: str, opener) -> list:
    """The json files of an add-config source: [(file name, bytes, url-or-path)]."""
    if "://" not in source:
        p = Path(source)
        if p.is_dir():
            paths = [x for x in sorted(p.glob("*.json")) if x.is_file() and x.stat().st_size <= MAX_CONFIG]
        elif p.is_file() and p.suffix.lower() == ".json":
            paths = [p]
        elif _BARE_REPO.match(source) and not p.exists():
            return _hf_config_files(parse_source(source, ep), ep, opener)
        else:
            raise _Fail(f"not a json file, folder or URL: {source}")
        return [(x.name, x.read_bytes(), str(x)) for x in paths]
    try:
        parsed = parse_source(source, ep)
    except ValueError:
        u = urllib.parse.urlsplit(source)
        if not u.path.lower().endswith(".json"):
            raise _Fail(f"not a Hugging Face URL and not a .json URL: {source}") from None
        return [(urllib.parse.unquote(u.path.rsplit("/", 1)[-1]), fetch(source, opener), source)]
    return _hf_config_files(parsed, ep, opener)


def _hf_config_files(parsed: dict, ep: str, opener) -> list:
    repo, rev, f = parsed["repo"], parsed["revision"], parsed["file"]
    if f:
        if not f.lower().endswith(".json"):
            raise _Fail(f"not a .json file: {f}")
        url = resolve_url(ep, repo, rev, f)
        return [(f.rsplit("/", 1)[-1], fetch(url, opener), url)]
    out = []
    for e in sorted(list_tree(ep, repo, rev, opener), key=lambda e: e["path"] or ""):
        p = e.get("path") or "/"
        if e.get("type") in (None, "file") and "/" not in p and p.lower().endswith(".json") \
                and (e.get("size") or 0) <= MAX_CONFIG:
            url = resolve_url(ep, repo, rev, p)
            out.append((p, fetch(url, opener), url))
    return out


def add_config(task_dir, name, source, env=None, opener=None) -> int:
    """Record the json file(s) of `source` as config(s) of model `name`, else as `extra_configs`.

    Returns 0 ok, 2 failure (nothing written). Never creates a `needs` entry.
    """
    env = os.environ if env is None else env
    task_dir = Path(task_dir)
    try:
        ep = endpoint(env)
    except FetchError as e:
        print(f"MODEL-SOURCE-FAIL {e}", file=sys.stderr)
        return 2
    name = _safe_name(name)
    if opener is None:
        opener = make_opener(ep, env)
    ms_dir = task_dir / "model-source"
    tmp = ms_dir / f".tmp-cfg-{name}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        try:
            files = _config_files(source, ep, opener)
            if not files:
                print(f"MODEL-SOURCE-NO-CONFIG {source}", file=sys.stderr)
                return 2
            saved = [_save_config(tmp, name, fn, data, url) for fn, data, url in files]
        except FetchError as e:
            print(f"MODEL-SOURCE-FETCH-FAIL {source} {e.status if e.status is not None else '-'} {e.detail}",
                  file=sys.stderr)
            return 2
        except _BadJson as e:
            print(f"MODEL-SOURCE-BAD-JSON {e}", file=sys.stderr)
            return 2
        except _Fail as e:
            print(f"MODEL-SOURCE-FETCH-FAIL {source} - {e}", file=sys.stderr)
            return 2
        final = ms_dir / name
        final.mkdir(parents=True, exist_ok=True)
        for c in saved:
            os.replace(tmp / c["name"], final / c["name"])
        rec = _load_record(task_dir)
        model = next((m for m in rec["models"] if m.get("name") == name), None)
        if model is not None:
            have = {c["name"] for c in saved}
            model["configs"] = [c for c in model.get("configs") or [] if c.get("name") not in have] + saved
            model["needs"] = [n for n in model.get("needs") or [] if n != "config-source"]
        else:
            extra = rec.setdefault("extra_configs", [])
            paths = {c["path"] for c in saved}
            rec["extra_configs"] = [c for c in extra if c.get("path") not in paths] + [
                dict(c, name=name) for c in saved
            ]
        _save_record(task_dir, rec, ep)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            ms_dir.rmdir()  # only when empty
        except OSError:
            pass
    for c in saved:
        print(f"MODEL-SOURCE-CONFIG {name} {c['name']} sha256={c['sha256'][:12]}")
    return 0


def _check_gguf(name: str, g: dict) -> list:
    p = Path(g.get("path") or "")
    if not p.is_file():
        return [("GGUF-MISSING", name, str(p))]
    with open(p, "rb") as f:
        if f.read(4) != b"GGUF":
            return [("GGUF-BAD-MAGIC", name, str(p))]
    if g.get("sha256"):
        if sha256_file(p) != g["sha256"]:
            return [("GGUF-CHANGED", name, f"{p} sha256 differs")]
    else:
        st = p.stat()
        if st.st_size != g.get("bytes") or st.st_mtime_ns != g.get("mtime_ns"):
            return [("GGUF-CHANGED", name, f"{p} bytes/mtime_ns differ")]
    return []


def check(task_dir) -> list:
    """Problems of the recorded model sources: [(code, name, detail)], empty when complete."""
    task_dir = Path(task_dir)
    p = task_dir / RECORD
    if not p.is_file():
        return [("MISSING", "-", "no model-source.json")]
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        return [("BAD-RECORD", "-", str(e))]
    models = rec.get("models") or []
    out = []
    if not models:
        out.append(("EMPTY", "-", "no model recorded"))
    for m in models:
        n = m.get("name", "?")
        for need in m.get("needs") or []:
            out.append(("NEEDS", n, need))
        for c in m.get("configs") or []:
            f = task_dir / c["path"]
            if not f.is_file():
                out.append(("CONFIG-MISSING", n, c["path"]))
            elif sha256_file(f) != c.get("sha256"):
                out.append(("CONFIG-CHANGED", n, c["path"]))
        if m.get("gguf"):
            out.extend(_check_gguf(n, m["gguf"]))
    for c in rec.get("extra_configs") or []:
        f = task_dir / c["path"]
        if not f.is_file():
            out.append(("CONFIG-MISSING", c.get("name", "?"), c["path"]))
        elif sha256_file(f) != c.get("sha256"):
            out.append(("CONFIG-CHANGED", c.get("name", "?"), c["path"]))
    return out


def _cmd_mirror_url(args) -> int:
    try:
        print(mirror_url(args.url, endpoint()))
    except (FetchError, ValueError) as e:
        print(f"MODEL-SOURCE-FAIL {e}", file=sys.stderr)
        return 2
    return 0


def _cmd_intake(args) -> int:
    rc, _ = intake(
        Path(args.task), args.source, name=args.name, gguf=args.gguf,
        gguf_files=tuple(args.gguf_file), download=not args.no_download,
    )
    return rc


def _cmd_add_config(args) -> int:
    return add_config(Path(args.task), args.name, args.source)


def _cmd_check(args) -> int:
    probs = check(Path(args.task))
    for code, n, d in probs:
        print(f"MODEL-SOURCE-{code} {n} {d}")
    return 1 if probs else 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="model_source.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mirror-url", help="print the URL rewritten to the mirror endpoint")
    m.add_argument("url")
    m.set_defaults(func=_cmd_mirror_url)
    i = sub.add_parser("intake", help="record a model source for the task")
    i.add_argument("task")
    i.add_argument("source")
    i.add_argument("--name")
    i.add_argument("--gguf")
    i.add_argument("--gguf-file", action="append", default=[])
    i.add_argument("--no-download", action="store_true")
    i.set_defaults(func=_cmd_intake)
    a = sub.add_parser("add-config", help="record config json file(s) (file, folder, HF or plain URL)")
    a.add_argument("task")
    a.add_argument("name")
    a.add_argument("source")
    a.set_defaults(func=_cmd_add_config)
    c = sub.add_parser("check", help="verify the recorded model sources")
    c.add_argument("task")
    c.set_defaults(func=_cmd_check)
    return ap


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
