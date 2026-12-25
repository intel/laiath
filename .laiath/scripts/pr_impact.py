#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PR impact analysis (pr-review R1b; plan.md section 5, contracts C3 / C3b).

  pr_impact.py scan <task>                       detectors M1-M7 in the review worktree -> impact.json (C3)
  pr_impact.py check <task>                      C3b (scope/reach.json) against C3 and C1; exit 1 on findings
  pr_impact.py add-reach <task> <key> --source rv:RV-<n>|redteam:RTR-<n> --evidence <file:line>
                                                 append one item to C3b (append only)

Detectors over-approximate; judgement may only prune with a one-line file:line cite.
Every subprocess goes through pr_review.run_allowed (D7). Env LAIATH_PR_CARGO_METADATA=<json file>
replaces `cargo metadata` (tests).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import capabilities  # noqa: E402

IMPACT_SCHEMA = "laiath.pr-impact/v1"
REACH_SCHEMA = "laiath.pr-reach/v1"
ALL_PARTS = tuple(p for parts in capabilities.PATH_PARTS.values() for p in parts)
CONFIG_REL = "laiath/crates/laiath-engine-base/src/model/config.rs"
REGISTRY_REL = "docs/features/feature-registry.yaml"
METADATA_ENV = "LAIATH_PR_CARGO_METADATA"

# M5: token in file path / enclosing fn names -> parts; no token -> every part (never only ar).
PATH_HINTS = (
    (r"batched_decode|batch_verify|cb_", ("cb_ar", "cb_spec")),
    (r"mtp|draft|verify|dflash", ("spec_solo", "cb_spec")),
)
NON_SERVED_CRATE = re.compile(r"(^|[-_])(tests?|benches|bench|testkit)([-_]|$)")
NON_SOURCE_DIRS = {"tests", "benches", "examples", "docs"}
BUILD_CONFIG_NAMES = {"build.rs", "CMakeLists.txt"}
QUANT_NAME_RE = re.compile(r"\bQ[0-9]_[0-9K](?:_[SML])?\b|turboquant|kv_dtype")
TOGGLE_RE = re.compile(r'env::var\(\s*"(LAIATH_\w+)"|\b(LAIATH_[A-Z0-9_]+)\b|\bfn\s+(default_\w+)|default_value')
KEY_RE = re.compile(r"^(?:feature:[A-Za-z0-9_.-]+|[A-Z]\w*:(?:%s))$" % "|".join(ALL_PARTS))
EVIDENCE_RE = re.compile(r"^\S+:\d+$")
PRUNE_RE = re.compile(r"^\S+:\d+\s+\S.*$")
SOURCE_RE = re.compile(r"^(?:rv:RV-\d+|redteam:RTR-\d+)$")


# ---------------------------------------------------------------- subprocess (D7)

def _run(argv: list[str], raw: bool = False) -> tuple[int, str]:
    from pr_review import run_allowed

    res = run_allowed(argv, raw=True) if raw else run_allowed(argv)
    if isinstance(res, str):
        return 0, res
    out = res.stdout
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    return int(getattr(res, "returncode", 0) or 0), out or ""


# ---------------------------------------------------------------- inputs

def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def arch_arms(text: str) -> list[tuple[str, str]]:
    """(arch string, ModelArch variant) per `from_arch_str` arm of config.rs text, `Other` excluded."""
    m = re.search(r"fn\s+from_arch_str[^{]*\{(.*?)\n\s*\}\n", text, re.S)
    body = m.group(1) if m else text
    arms = re.findall(r'^\s*"([^"]+)"\s*=>\s*ModelArch::(\w+),', body, re.M)
    return [(s, v) for s, v in arms if v != "Other"]


def _arches(worktree: Path) -> list[str]:
    """ModelArch variants parsed from `from_arch_str` arms, `Other` excluded (RT-16)."""
    cfg = worktree / CONFIG_REL
    text = cfg.read_text(encoding="utf-8") if cfg.is_file() else ""
    out: list[str] = []
    for _, n in arch_arms(text):
        if n not in out:
            out.append(n)
    return out


def _git_show(worktree: Path, rev: str, rel: str) -> str:
    """Blob text at `rev`; '' when the blob does not exist there; RuntimeError when `rev` or the read fails."""
    wt = str(worktree)
    rc, _ = _run(["git", "-C", wt, "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"])
    if rc != 0:
        raise RuntimeError(f"merge_base {rev} not readable in {wt}")
    rc, _ = _run(["git", "-C", wt, "rev-parse", "--verify", "-q", f"{rev}:{rel}"])
    if rc != 0:
        return ""
    rc, out = _run(["git", "-C", wt, "show", f"{rev}:{rel}"])
    if rc != 0:
        raise RuntimeError(f"git show {rev}:{rel} failed in {wt}")
    return out


def _base_registry(worktree: Path, merge_base: str) -> list[dict]:
    """Feature registry entries at merge_base; [] when the registry blob is absent there."""
    text = _git_show(worktree, merge_base, REGISTRY_REL)
    if not text.strip():
        return []
    import validate_feature_registry as vfr

    data = vfr._import_yaml().safe_load(text) or {}
    return [f for f in data.get("features") or [] if isinstance(f, dict)]


def _base_keys(worktree: Path, merge_base: str) -> dict:
    """Arch variants and feature ids that exist at merge_base (CW1)."""
    arches: list[str] = []
    for _, v in arch_arms(_git_show(worktree, merge_base, CONFIG_REL)):
        if v not in arches:
            arches.append(v)
    features: list[str] = []
    for f in _base_registry(worktree, merge_base):
        if isinstance(f.get("feature_id"), str) and f["feature_id"] not in features:
            features.append(f["feature_id"])
    return {"arches": arches, "features": features}


def _feature_hits(features: list[dict], files: list[str]) -> list[tuple]:
    """(feature_id, entry, first touched file) per (feature, code_ref) hit."""
    import config_candidates as cc

    out = []
    for f in features:
        fid = f.get("feature_id")
        if not isinstance(fid, str):
            continue
        for ref in cc._feature_refs(f):
            hit = next((t for t in files if cc._match(ref, t)), None)
            if hit is not None:
                out.append((fid, f, hit))
    return out


def _registry_changes(base_feats: list[dict], head_feats: list[dict]) -> list[dict]:
    """Base features the PR removes (a rename is a removal) or re-points (code_refs differ), sorted by id."""
    import config_candidates as cc

    head = {f.get("feature_id"): f for f in head_feats if isinstance(f.get("feature_id"), str)}
    head_n: dict = {}
    for f in head_feats:
        if isinstance(f.get("feature_id"), str):
            head_n[f["feature_id"]] = head_n.get(f["feature_id"], 0) + 1
    out = []
    for b in base_feats:
        fid = b.get("feature_id")
        if not isinstance(fid, str):
            continue
        h = head.get(fid)
        if h is None:
            out.append({"feature_id": fid, "change": "removed"})
        elif head_n.get(fid, 0) > 1:  # a duplicate id can hide a re-point behind an unchanged copy
            out.append({"feature_id": fid, "change": "duplicate"})
        elif sorted(cc._feature_refs(b)) != sorted(cc._feature_refs(h)):
            out.append({"feature_id": fid, "change": "refs-changed",
                        "base_refs": sorted(cc._feature_refs(b)), "head_refs": sorted(cc._feature_refs(h))})
    return sorted(out, key=lambda c: c["feature_id"])


def key_at_base(impact: dict, key: str) -> bool:
    """True when `key` existed at merge_base; an impact without base_keys -> True (the one definition)."""
    bk = impact.get("base_keys") if isinstance(impact, dict) else None
    if not isinstance(bk, dict):
        return True
    if key.startswith("feature:"):
        return key[len("feature:"):] in (bk.get("features") or [])
    return key.split(":", 1)[0] in (bk.get("arches") or [])


def _metadata(worktree: Path) -> dict:
    env = os.environ.get(METADATA_ENV)
    if env:
        return json.loads(Path(env).read_text(encoding="utf-8"))
    rc, out = _run(["cargo", "metadata", "--format-version", "1", "--no-deps",
                    "--manifest-path", str(worktree / "laiath" / "Cargo.toml")])
    if rc != 0:
        raise RuntimeError("cargo metadata failed")
    return json.loads(out)


def _crates(meta: dict, worktree: Path) -> dict:
    """name -> {dir (repo-relative posix), deps [workspace names]}."""
    pk = meta.get("packages") or []
    names = {p["name"] for p in pk}
    out = {}
    for p in pk:
        d = Path(p["manifest_path"]).parent
        try:
            rel = d.resolve().relative_to(worktree.resolve()).as_posix()
        except ValueError:
            rel = d.as_posix()
        out[p["name"]] = {"dir": rel, "deps": sorted({x["name"] for x in p.get("dependencies") or []
                                                      if x["name"] in names})}
    return out


def _crate_of(path: str, crates: dict):
    best = None
    for name, c in crates.items():
        d = c["dir"].rstrip("/")
        if path == d or path.startswith(d + "/"):
            if best is None or len(d) > len(crates[best]["dir"].rstrip("/")):
                best = name
    return best


def _closure(changed: set[str], crates: dict) -> list[str]:
    seen = set(changed)
    grew = True
    while grew:
        grew = False
        for name, c in crates.items():
            if name not in seen and seen & set(c["deps"]):
                seen.add(name)
                grew = True
    return sorted(seen)


# ---------------------------------------------------------------- M1 diff

_HUNK_HDR = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\s*(.*)$")


def hunk_counts(line: str):
    """`@@ -a[,b] +c[,d] @@ <ctx>` -> (new_start, old_count, new_count, ctx); a missing count is 1; None when
    `line` is not a hunk header. The one hunk-header parser (pr_rv_scan imports it)."""
    m = _HUNK_HDR.match(line)
    if not m:
        return None
    return (int(m.group(2)), 1 if m.group(1) is None else int(m.group(1)),
            1 if m.group(3) is None else int(m.group(3)), m.group(4))

def _diff(worktree: Path, merge_base: str, head: str, allowed: list[str] | None = None) -> dict:
    """file -> [{start, ctx, lines: [text]}] from `git diff -U0`. Split on "\\n" only (a FF/VT/FS/NEL/U+2028/CR
    inside a PR line never starts a header); `allowed` (the intake file list): an extra key raises."""
    rc, out = _run(["git", "-C", str(worktree), "-c", "core.quotePath=false",
                    "-c", "attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904", "diff", "-U0", "--no-renames",
                    "--text", "--no-ext-diff", "--no-textconv", f"{merge_base}..{head}"], raw=True)
    if rc != 0:
        raise RuntimeError("git diff failed")
    files: dict = {}
    cur = None
    old_left = new_left = 0
    can_nonl = False
    for ln in out.split("\n"):
        if ln.endswith("\r"):
            ln = ln[:-1]
        if old_left > 0 or new_left > 0:
            # inside a hunk every line is content, whatever it starts with (a `+++ ` line is an added `++ ` line)
            c = ln[:1]
            if c == " " and old_left > 0 and new_left > 0:
                old_left -= 1
                new_left -= 1
            elif c == "-" and old_left > 0:
                old_left -= 1
                files[cur][-1]["lines"].append(ln)
            elif c == "+" and new_left > 0:
                new_left -= 1
                files[cur][-1]["lines"].append(ln)
            elif c == "\\" and can_nonl:
                can_nonl = False
                continue
            else:
                raise RuntimeError(f"hunk count mismatch in {cur}: {ln!r}")
            can_nonl = True
            continue
        if ln.startswith("\\") and can_nonl:
            can_nonl = False
            continue
        can_nonl = False
        if ln.startswith("diff --git "):
            rest = ln[len("diff --git "):]
            half = (len(rest) - 1) // 2  # --no-renames: both halves are the same path, so the split is exact
            a_part, b_part = rest[:half], rest[half + 1:]
            if (len(rest) % 2 == 0 or rest[half] != " " or not a_part.startswith("a/")
                    or not b_part.startswith("b/") or a_part[2:] != b_part[2:] or a_part.startswith('a/"')):
                raise RuntimeError(f"unparseable diff header (quoted or odd path): {ln}")
            cur = b_part[2:]
            files.setdefault(cur, [])
        elif ln.startswith("@@") and cur is not None:
            hc = hunk_counts(ln)
            if hc is None:
                raise RuntimeError(f"unparseable hunk header in {cur}: {ln!r}")
            start, old_left, new_left, ctx = hc
            files[cur].append({"start": start, "ctx": ctx, "lines": []})
    if old_left > 0 or new_left > 0:
        raise RuntimeError(f"truncated hunk in {cur}")
    if allowed is not None:
        extra = sorted(set(files) - set(allowed))
        if extra:
            raise RuntimeError(f"diff path not in the intake file list: {extra[0]!r}")
    return files


# ---------------------------------------------------------------- path rules

def _families(arches: list[str]) -> dict:
    return {a: re.match(r"[A-Za-z]+", a).group(0).lower() for a in arches}


def _arch_hits(path: str, hunks: list, arches: list[str]):
    """Arches the arch-specific path rule names for `path`, or None when the file is shared (M4)."""
    fam = _families(arches)
    segs = [s.rsplit(".", 1)[0].lower() for s in path.split("/")]
    if segs[-1] == "arches":
        text = " ".join(l for h in hunks for l in h["lines"]).lower()
        named = [a for a in arches if a.lower() in text]
        return named or None
    hit: set[str] = set()
    for s in segs:
        spec = [a for a in arches if s.startswith(a.lower())]
        if spec:
            hit.update(spec)
        else:
            hit.update(a for a in arches if s.startswith(fam[a]))
    return sorted(hit) or None


def _parts(path: str, hunks: list) -> list[str]:
    text = path.lower() + " " + " ".join(
        n.lower() for h in hunks for n in re.findall(r"\bfn\s+(\w+)", h["ctx"] + " " + " ".join(h["lines"])))
    got: list[str] = []
    for rx, parts in PATH_HINTS:
        if re.search(rx, text):
            got.extend(p for p in parts if p not in got)
    return got or list(ALL_PARTS)


def _is_build_config(path: str, hunks: list) -> bool:
    base = path.rsplit("/", 1)[-1]
    if base in BUILD_CONFIG_NAMES or re.search(r"(^|/)\.cargo/config", path):
        return True
    if "aot" in base.lower():
        return True
    return any(re.search(r"\baot\b|aot_target", l, re.I) for h in hunks for l in h["lines"])


def _first_line(path: str, hunks: list) -> str:
    return f"{path}:{hunks[0]['start'] if hunks else 1}"


# ---------------------------------------------------------------- walks (pure python, no rg)

def _readers(worktree: Path, word: str, exclude: str = "") -> list[str]:
    rx = re.compile(r"\b%s\b" % re.escape(word))
    base = worktree / "laiath" / "crates"
    out = []
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in ("target", ".git")]
        for f in files:
            if not f.endswith(".rs"):
                continue
            p = Path(root) / f
            rel = p.relative_to(worktree).as_posix()
            if rel == exclude:
                continue
            try:
                if rx.search(p.read_text(encoding="utf-8", errors="replace")):
                    out.append(rel)
            except OSError:
                pass
    return sorted(out)


def _toggle_names(worktree: Path, path: str, hunks: list) -> list[str]:
    names: list[str] = []
    for h in hunks:
        for ln in h["lines"]:
            body = ln[1:]
            for m in TOGGLE_RE.finditer(body):
                n = m.group(1) or m.group(2) or m.group(3)
                if n is None and "default_value" in body:
                    f = worktree / path
                    if f.is_file():
                        src = f.read_text(encoding="utf-8", errors="replace").splitlines()
                        for back in range(h["start"] - 2, max(h["start"] - 8, -1), -1):
                            fm = re.match(r"^\s*(?:pub\s+)?(\w+)\s*:", src[back]) if back < len(src) else None
                            if fm:
                                n = fm.group(1)
                                break
                if n and n not in names:
                    names.append(n)
    return names


# ---------------------------------------------------------------- unsupported models

def _norm_quant(q: str) -> str:
    return str(q).lower().replace("_", "-")


def unsupported_policy() -> dict:
    """policy `unsupported` ({} when the policy file is missing or has none): quants and arch_quants the engine lacks."""
    try:
        pol = json.loads((Path(__file__).resolve().parents[1] / "pr-review-policy.json").read_text(encoding="utf-8"))
        u = pol.get("unsupported")
        return u if isinstance(u, dict) else {}
    except (OSError, ValueError):
        return {}


def unsupported_quant_keys(u: dict | None = None) -> set:
    """Reach keys `feature:quant-<q>` of a quant unsupported for every arch."""
    u = unsupported_policy() if u is None else u
    return {"feature:quant-" + _norm_quant(q) for q in u.get("quants") or []}


def apply_unsupported(items: list, u: dict | None = None) -> list:
    """Drop the reach items of an unsupported quant and strip an arch's unsupported quant from the quant_sensitive of
    that arch's items, so no regression case, claim or preflight gap is asked for a model the engine does not run."""
    u = unsupported_policy() if u is None else u
    drop = unsupported_quant_keys(u)
    arch_q = {a: {_norm_quant(q) for q in qs or []} for a, qs in (u.get("arch_quants") or {}).items()}
    out = []
    for it in items:
        if it.get("key") in drop:
            continue
        arch = str(it.get("key", "")).split(":", 1)[0]
        if arch in arch_q and it.get("quant_sensitive"):
            keep = [q for q in it["quant_sensitive"] if _norm_quant(q) not in arch_q[arch]]
            if keep:
                it["quant_sensitive"] = keep
            else:
                del it["quant_sensitive"]
        out.append(it)
    return out


# ---------------------------------------------------------------- items

class _Items:
    def __init__(self):
        self.d: dict = {}

    def add(self, key, kind, source, evidence, **extra):
        it = self.d.setdefault(key, {"key": key, "kind": kind, "sources": [], "evidence": []})
        if source not in it["sources"]:
            it["sources"].append(source)
        if evidence not in it["evidence"]:
            it["evidence"].append(evidence)
        for k, v in extra.items():
            if k == "quant_sensitive":
                it[k] = sorted(set(it.get(k, [])) | set(v))
            elif k == "platform_sensitive":
                it[k] = bool(it.get(k)) or bool(v)
            else:
                it.setdefault(k, v)

    def model_path(self, arch, parts, source, evidence, **extra):
        for p in parts:
            self.add(f"{arch}:{p}", "model-path", source, evidence, part=p, **extra)


def _feature_model(feat: dict, arches: list[str]) -> str:
    texts: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "model" and isinstance(v, str):
                    texts.append(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(feat)
    texts.append(str(feat.get("feature_id", "")))
    texts.append(str(feat.get("feature_name", "")))
    blob = " ".join(texts).lower().replace("_", "").replace("-", "").replace(" ", "")
    for a in arches:
        if a.lower() in blob:
            return a
    for a in arches:
        if _families(arches)[a] in blob:
            return a
    return arches[0] if arches else ""


def _rv_candidates(task: Path):
    f = task / "rv-candidates.txt"
    if not f.is_file():
        return []
    out = []
    for ln in f.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^RV-CANDIDATE\s+(\S+)\s+(RV-(\d+))\s+(\S+:\d+)\s*(.*)$", ln)
        if m and int(m.group(3)) in (5, 6, 11):
            out.append({"id": m.group(1), "rv": m.group(2), "loc": m.group(4), "snippet": m.group(5)})
    return out


def scan(task_dir) -> dict:
    out = _derive(task_dir, rv=True)
    (Path(task_dir) / "impact.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _derive(task_dir, rv: bool) -> dict:
    """The M1-M7 detectors; `rv=False` skips M7 (rv-candidates.txt appears after the scan: check_findings)."""
    task = Path(task_dir)
    c1 = _load(task / "pr-intake.json")
    if not isinstance(c1, dict):
        raise RuntimeError("pr-intake.json missing or malformed")
    wt = Path(c1["worktree"])
    head, mb = c1["head_sha"], c1["merge_base"]
    arches = _arches(wt)
    if not arches:
        raise RuntimeError(f"no ModelArch arms parsed from {CONFIG_REL}")
    base_keys = _base_keys(wt, mb)
    if not base_keys["arches"]:
        raise RuntimeError(f"no ModelArch arms parsed from {CONFIG_REL} at merge_base {mb}")
    arches = arches + [a for a in base_keys["arches"] if a not in arches]
    meta = _metadata(wt)
    crates = _crates(meta, wt)
    c1_files = c1.get("files")
    diff = _diff(wt, mb, head, c1_files if isinstance(c1_files, list) else None)
    files = sorted(diff)

    changed = {c for f in files for c in [_crate_of(f, crates)] if c}
    items = _Items()
    platform = False
    for f in files:
        hunks = diff[f]
        ev = _first_line(f, hunks)
        crate = _crate_of(f, crates)
        quant = sorted({m.group(0) for h in hunks for l in h["lines"] for m in QUANT_NAME_RE.finditer(l)})
        build = _is_build_config(f, hunks)
        platform = platform or build
        extra = {}
        if quant:
            extra["quant_sensitive"] = quant
        in_src = crate is not None and not (set(f.split("/")) & NON_SOURCE_DIRS) and not f.endswith(".md")
        served = crate is not None and not NON_SERVED_CRATE.search(crate)
        if (served and in_src) or build:
            hit = _arch_hits(f, hunks, arches)
            parts = _parts(f, hunks)
            if hit:
                for a in hit:
                    items.model_path(a, parts, "M4", ev, **extra)
            else:
                for a in arches:
                    items.model_path(a, parts, "M2", ev, **extra)
            # M4 callers of a changed fn, one level
            for h in hunks:
                for fn in re.findall(r"\bfn\s+(\w+)", h["ctx"] + " " + " ".join(h["lines"])):
                    if len(fn) < 4:
                        continue
                    for rd in _readers(wt, fn, exclude=f):
                        for a in _arch_hits(rd, [], arches) or []:
                            items.model_path(a, parts, "M4", ev)
        # M6 toggles / defaults -> readers
        for name in _toggle_names(wt, f, hunks):
            for rd in _readers(wt, name, exclude=f):
                ra = _arch_hits(rd, [], arches) or arches
                for a in ra:
                    items.model_path(a, _parts(rd, []), "M6", ev, **extra)

    # M3 features
    registry_changes: list[dict] = []
    try:
        import config_candidates as cc

        head_feats = cc._features(wt)
        base_feats = _base_registry(wt, mb)
        reg = {x.get("feature_id"): x for x in base_feats}
        reg.update({x.get("feature_id"): x for x in head_feats})
        for fid, _entry, touched in _feature_hits(head_feats, files) + _feature_hits(base_feats, files):
            items.add(f"feature:{fid}", "feature", "M3", _first_line(touched, diff.get(touched, [])),
                      model=_feature_model(reg.get(fid, {}), arches))
        registry_changes = _registry_changes(base_feats, head_feats)
        for ch in registry_changes:
            fid = ch["feature_id"]
            items.add(f"feature:{fid}", "feature", "M3", _first_line(REGISTRY_REL, diff.get(REGISTRY_REL, [])),
                      model=_feature_model(reg.get(fid, {}), arches), registry_change=ch["change"])
    except ImportError:
        pass

    # M7 rv-scan candidates
    for c in (_rv_candidates(task) if rv else []):
        text = c["snippet"].lower()
        named = [a for a in arches if a.lower() in text]
        path = c["loc"].rsplit(":", 1)[0]
        parts = _parts(path, diff.get(path, []))
        for a in named or arches:
            items.model_path(a, parts, "rv-scan", c["loc"])

    out_items = apply_unsupported(list(items.d.values()))
    if platform:
        for it in out_items:
            it["platform_sensitive"] = True
    out = {
        "schema": IMPACT_SCHEMA,
        "head_sha": head,
        "merge_base": mb,
        "files": files,
        "platform_sensitive": platform,
        "base_keys": base_keys,
        "registry_changes": registry_changes,
        "crates": {"changed": sorted(changed), "reverse_closure": _closure(changed, crates)},
        "items": sorted(out_items, key=lambda i: i["key"]),
    }
    return out


# ---------------------------------------------------------------- check / add-reach

def _effective(reach_items: list) -> dict:
    """key -> a `kept: true` C3b entry when any exists (an appended REACH-ADD is never overridden by a later
    prune, DA-5), else the last entry (whose prune cite check_findings validates)."""
    eff = {}
    for it in reach_items:
        if isinstance(it, dict) and isinstance(it.get("key"), str):
            old = eff.get(it["key"])
            if old is None or old.get("kept") is not True:
                eff[it["key"]] = it
    return eff


def check_findings(task_dir) -> list[tuple[str, str]]:
    task = Path(task_dir)
    c1 = _load(task / "pr-intake.json")
    c3 = _load(task / "impact.json")
    c3b = _load(task / "scope" / "reach.json")
    out: list[tuple[str, str]] = []
    if not isinstance(c1, dict):
        return [("intake-missing", "pr-intake.json missing or malformed")]
    if not isinstance(c3, dict):
        return [("impact-missing", "impact.json missing: run pr_impact.py scan")]
    if not isinstance(c3b, dict) or not isinstance(c3b.get("items"), list):
        return [("reach-missing", "scope/reach.json missing or has no items list")]
    for k in ("head_sha", "merge_base"):
        if c3.get(k) != c1.get(k):
            out.append(("pin-mismatch", f"impact.json {k} {c3.get(k)} != pr-intake.json {c1.get(k)}"))
    wt = c1.get("worktree")
    fresh_changes = None
    why = ""
    fresh = None
    if not wt or not c1.get("merge_base"):
        why = "pr-intake.json has no worktree or merge_base"
    else:
        try:
            fresh = _base_keys(Path(wt), c1["merge_base"])
            if not fresh["arches"]:
                why = f"no ModelArch arms parsed from {CONFIG_REL} at merge_base"
                fresh = None
            else:
                import config_candidates as cc

                fresh_changes = _registry_changes(_base_registry(Path(wt), c1["merge_base"]),
                                                  cc._features(Path(wt)))
        except (RuntimeError, OSError, ValueError, ImportError) as e:
            why = str(e) or type(e).__name__
            fresh = None
            fresh_changes = None
    if fresh is None or fresh_changes is None:
        out.append(("base-keys-mismatch", f"base_keys cannot be re-derived at merge_base: {why}"))
    else:
        try:  # item key set: every re-derived key (M1-M6) must be in impact.json items
            have_items = {i.get("key") for i in c3.get("items") or [] if isinstance(i, dict)}
            missing = sorted(i["key"] for i in _derive(task, rv=False)["items"] if i["key"] not in have_items)
            if missing:
                out.append(("base-keys-mismatch", "impact.json items lack re-derived keys: " + ", ".join(missing)))
        except (RuntimeError, OSError, ValueError, ImportError) as e:
            out.append(("base-keys-mismatch", f"impact items cannot be re-derived: {str(e) or type(e).__name__}"))
        have = c3.get("base_keys")
        if (not isinstance(have, dict)
                or sorted(have.get("arches") or []) != sorted(fresh["arches"])
                or sorted(have.get("features") or []) != sorted(fresh["features"])):
            out.append(("base-keys-mismatch", "impact.json base_keys differs from the one re-derived at merge_base"))
        have_ch = c3.get("registry_changes")
        dump = lambda L: sorted(json.dumps(x, sort_keys=True) for x in L)  # noqa: E731
        have_keys = {i.get("key") for i in c3.get("items") or [] if isinstance(i, dict)}
        if (not isinstance(have_ch, list) or dump(have_ch) != dump(fresh_changes)
                or any(f"feature:{ch['feature_id']}" not in have_keys for ch in fresh_changes)):
            out.append(("base-keys-mismatch",
                        "registry_changes differs from the one re-derived at merge_base (or a changed id has no feature item)"))
    eff = _effective(c3b["items"])
    for ch in fresh_changes or []:
        k = f"feature:{ch['feature_id']}"
        e = eff.get(k)
        if e is not None and e.get("kept") is not True:
            out.append(("registry-key-pruned",
                        f"{k}: a base feature the PR removes or re-points in the registry is never pruned"))
    by_key: dict[str, list] = {}
    for it in c3b["items"]:
        if isinstance(it, dict) and isinstance(it.get("key"), str):
            by_key.setdefault(it["key"], []).append(it)
    for it in c3.get("items") or []:
        key = it.get("key")
        if key not in eff:
            out.append(("item-missing", f"{key} is in impact.json but not in scope/reach.json"))
    for key, it in eff.items():
        kept = it.get("kept")
        if kept is True:
            continue
        for e in by_key.get(key) or [it]:
            k2 = e.get("kept")
            cite = k2.get("pruned") if isinstance(k2, dict) else None
            if not isinstance(cite, str) or "\n" in cite or not PRUNE_RE.match(cite.strip()):
                out.append(("prune-no-cite", f"{key}: a prune needs one line '<file>:<line> <why unreachable>'"))
                break
    return out


def _claimed_keys(task: Path) -> set[str]:
    sc = _load(task / "scope" / "pr-scope.json")
    keys: set[str] = set()
    for c in (sc or {}).get("claims") or []:
        for f in c.get("features") or []:
            keys.add(f"feature:{f}")
        for m in c.get("models") or []:
            for p in c.get("paths") or []:
                for part in capabilities.PATH_PARTS.get(p, (p,)):
                    keys.add(f"{m}:{part}")
    return keys


def add_reach(task_dir, key: str, source: str, evidence: str) -> dict:
    if not KEY_RE.match(key) or key.startswith("Other:"):
        raise ValueError(f"bad key {key!r} (want <ModelArch>:<part> or feature:<id>)")
    if not SOURCE_RE.match(source):
        raise ValueError(f"bad source {source!r} (want rv:RV-<n> or redteam:RTR-<n>)")
    if not EVIDENCE_RE.match(evidence):
        raise ValueError(f"bad evidence {evidence!r} (want <file>:<line>)")
    task = Path(task_dir)
    path = task / "scope" / "reach.json"
    data = _load(path) if path.is_file() else None
    if not isinstance(data, dict):
        data = {"schema": REACH_SCHEMA, "items": []}
    entry = {"key": key, "claimed": key in _claimed_keys(task), "source": source, "kept": True,
             "evidence": evidence}
    data.setdefault("items", []).append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return entry


UNRUN_REASONS = frozenset({"model-unavailable", "driver-unreachable"})


def set_unrun(task_dir, key: str, reason: str, evidence: str) -> int:
    """Record every reach.json item of `key` as unrun with `reason`; returns the item count."""
    if reason not in UNRUN_REASONS:
        raise ValueError(f"bad reason {reason!r} (one of {', '.join(sorted(UNRUN_REASONS))})")
    task = Path(task_dir).resolve()
    path = task / "scope" / "reach.json"
    data = _load(path) if path.is_file() else None
    items = [i for i in (data or {}).get("items") or [] if isinstance(i, dict) and i.get("key") == key]
    if not items:
        raise ValueError(f"key {key!r} is not in scope/reach.json")
    ev = (task / evidence).resolve()
    if task not in ev.parents:
        raise ValueError(f"evidence {evidence!r} resolves outside the task dir")
    if not ev.is_file():
        raise ValueError(f"evidence file {evidence!r} does not exist")
    for i in items:
        i["unrun_reason"] = reason
        i["unrun_evidence"] = evidence
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return len(items)


# ---------------------------------------------------------------- CLI

def main(argv: list[str]) -> int:
    usage = ("usage: pr_impact.py scan <task> | check <task> | "
             "add-reach <task> <key> --source rv:RV-<n>|redteam:RTR-<n> --evidence <file:line> | "
             "set-unrun <task> <key> --reason model-unavailable|driver-unreachable --evidence <task-relative diagnosis file>")
    if len(argv) < 2 or argv[0] not in ("scan", "check", "add-reach", "set-unrun"):
        print(usage, file=sys.stderr)
        return 2
    cmd, task = argv[0], argv[1]
    try:
        if cmd == "scan":
            out = scan(task)
            print(f"pr_impact: {len(out['items'])} items, {len(out['files'])} files -> impact.json")
            return 0
        if cmd == "check":
            fs = check_findings(task)
            for code, msg in fs:
                print(f"{code} {msg}")
            if not fs:
                print("pr_impact check ok")
            return 1 if fs else 0
        rest = argv[2:]
        opts = {}
        pos = []
        i = 0
        while i < len(rest):
            if rest[i] in ("--source", "--evidence", "--reason") and i + 1 < len(rest):
                opts[rest[i]] = rest[i + 1]
                i += 2
            else:
                pos.append(rest[i])
                i += 1
        if cmd == "set-unrun":
            if len(pos) != 1 or "--reason" not in opts or "--evidence" not in opts:
                print(usage, file=sys.stderr)
                return 2
            n = set_unrun(task, pos[0], opts["--reason"], opts["--evidence"])
            print(f"pr_impact: {pos[0]} unrun {opts['--reason']} ({n} items)")
            return 0
        if len(pos) != 1 or "--source" not in opts or "--evidence" not in opts:
            print(usage, file=sys.stderr)
            return 2
        add_reach(task, pos[0], opts["--source"], opts["--evidence"])
        print(f"pr_impact: appended {pos[0]}")
        return 0
    except (RuntimeError, ValueError, OSError) as e:
        print(f"pr_impact: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
