# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Open-source parity catalog: loader, matcher, redactor and entry adder.

One forbidden-pattern catalog serves every surface (pre-commit, pre-push, export gate, agent
self-audit). Two files, merged public first:

    docs/harness/oss-parity-catalog.yaml                              shape rules (ships publicly)
    embargo/tools/open_source_export/catalog.internal.yaml            concrete internal values (overlay)

A public checkout has no overlay: the loader runs the public rules only. Schema:
`schema: oss-parity-catalog/v1`, top-level key `entries` (a list) and an optional list `scan_skip_allow` (path, sha256, reason: a file the scan cannot read, accepted by content hash). Playbook: docs/harness/open-source-parity-playbook.md.

API: load(root, overlay=True) -> Catalog; Catalog.scan_text(text, path, surface) -> [Finding];
Catalog.redact(text, path) -> str; add_entry(root, raw, overlay=None) -> Path.
"""
from __future__ import annotations

import bisect
import datetime
import importlib.util
import ipaddress
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

SCHEMA = "oss-parity-catalog/v1"
PUBLIC_REL = "docs/harness/oss-parity-catalog.yaml"
OVERLAY_REL = "tools/open_source_export/catalog.internal.yaml"  # relative to embargo/
OVERLAY_PATH = "embargo/" + OVERLAY_REL
PUBLIC_ONLY_NOTICE = "catalog: public-only (no embargo overlay)"

SURFACES = ("precommit", "prepush", "export")
CLASSES = ("host", "ip-net", "user", "path", "codename", "org-remote", "email", "url",
           "secret-shape", "embargo-pointer")
KINDS = ("literal", "regex", "cidr")
ACTIONS = ("block", "warn", "redact", "rewrite-neutral", "ignore")
SEVERITIES = ("high", "medium", "low")
_KEYS = {"id", "class", "kind", "pattern", "match", "scope", "severity", "action", "replacement",
         "allow", "rationale", "owner", "added", "fixtures", "skip_line", "ignorecase", "enforce"}
_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_QUAD_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?!\d)(?!\.\d)")


class CatalogError(Exception):
    """A malformed catalog or entry. Callers fail closed (scan_refs exits 2)."""


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    id: str
    cls: str
    action: str
    matched: str
    enforce: bool = False


def _glob_re(g: str) -> re.Pattern:
    out, i = [], 0
    while i < len(g):
        if g.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif g.startswith("**", i):
            out.append(".*")
            i += 2
        elif g[i] == "*":
            out.append("[^/]*")
            i += 1
        elif g[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(g[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def _any_glob(globs: list[re.Pattern], path: str) -> bool:
    return any(g.match(path) for g in globs)


def _is_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _literal_re(pat: str, host: bool, flags: int) -> re.Pattern:
    """Word-aware literal: no match inside a longer identifier or version-like token. A pattern
    that starts or ends with a non-word character (`.sh.corp`, `/opt/x/`) is open on that side."""
    pre = (r"(?<![\w-])" if host else r"(?<![\w.-])") if _is_word(pat[0]) else ""
    post = ""
    if _is_word(pat[-1]):
        post = r"(?![\w-])" + ("" if host else r"(?!\.\w)")
    return re.compile(pre + re.escape(pat) + post, flags)


class Entry:
    def __init__(self, raw: dict, origin: str, source: str):
        self.raw, self.origin, self.source = raw, origin, source
        if not isinstance(raw, dict):
            raise CatalogError(f"{source}: an entry must be a mapping")
        bad = set(raw) - _KEYS
        if bad:
            raise CatalogError(f"{source}: entry {raw.get('id')!r} has unknown keys {sorted(bad)}")
        for k in ("id", "class", "kind", "pattern", "fixtures"):
            if k not in raw:
                raise CatalogError(f"{source}: entry {raw.get('id')!r} lacks required key {k!r}")
        self.id = str(raw["id"])
        if not _ID_RE.match(self.id):
            raise CatalogError(f"{source}: id {self.id!r} must be kebab-case")
        self.cls, self.kind = raw["class"], raw["kind"]
        if self.cls not in CLASSES:
            raise CatalogError(f"{source}: {self.id}: class {self.cls!r} not in {CLASSES}")
        if self.kind not in KINDS:
            raise CatalogError(f"{source}: {self.id}: kind {self.kind!r} not in {KINDS}")
        self.severity = raw.get("severity", "medium")
        if self.severity not in SEVERITIES:
            raise CatalogError(f"{source}: {self.id}: severity {self.severity!r}")
        act = raw.get("action") or {}
        if not isinstance(act, dict) or set(act) - set(SURFACES):
            raise CatalogError(f"{source}: {self.id}: action must map {SURFACES}")
        self.action = {s: act.get(s, "warn") for s in SURFACES}
        for s, a in self.action.items():
            if a not in ACTIONS:
                raise CatalogError(f"{source}: {self.id}: action.{s} {a!r} not in {ACTIONS}")
        self.enforce = raw.get("enforce", False)
        if not isinstance(self.enforce, bool):
            raise CatalogError(f"{source}: {self.id}: enforce must be true or false")
        self.replacement = raw.get("replacement")
        if self.replacement is not None and not isinstance(self.replacement, str):
            raise CatalogError(f"{source}: {self.id}: replacement must be a string")
        if any(a in ("redact", "rewrite-neutral") for a in self.action.values()) and self.replacement is None:
            raise CatalogError(f"{source}: {self.id}: redact/rewrite-neutral needs a replacement")
        scope = raw.get("scope") or {}
        inc, exc = scope.get("include") or ["**"], list(scope.get("exclude") or [])
        if origin == "overlay":
            exc.append("embargo/**")  # the export drops embargo/, scanning it is noise
        self._inc, self._exc = [_glob_re(g) for g in inc], [_glob_re(g) for g in exc]
        self._allow = []
        for a in raw.get("allow") or []:
            if not isinstance(a, dict) or "path" not in a or not a.get("reason"):
                raise CatalogError(f"{source}: {self.id}: allow items need path and reason")
            self._allow.append(_glob_re(a["path"]))
        fx = raw["fixtures"]
        if not (isinstance(fx, dict) and isinstance(fx.get("positive"), list) and fx["positive"]
                and isinstance(fx.get("negative"), list) and fx["negative"]):
            raise CatalogError(f"{source}: {self.id}: fixtures need >= 1 positive and >= 1 negative text")
        self.positive, self.negative = [str(x) for x in fx["positive"]], [str(x) for x in fx["negative"]]
        ic = raw.get("ignorecase")
        flags = re.IGNORECASE if (self.cls in ("host", "org-remote") if ic is None else ic) else 0
        self._nets = []
        self._re = None
        pat = raw["pattern"]
        try:
            if self.kind == "cidr":
                items = pat if isinstance(pat, list) else [pat]
                self._nets = [ipaddress.ip_network(str(p), strict=False) for p in items]
            elif self.kind == "regex":
                self._re = re.compile(str(pat), flags)
            else:
                if raw.get("match", "word") not in ("word", "substring"):
                    raise CatalogError(f"{source}: {self.id}: match must be word or substring")
                if raw.get("match", "word") == "substring":
                    self._re = re.compile(re.escape(str(pat)), flags)
                else:
                    self._re = _literal_re(str(pat), self.cls == "host", flags)
            self.skip_line = re.compile(raw["skip_line"]) if raw.get("skip_line") else None
        except (re.error, ValueError) as exc_:
            raise CatalogError(f"{source}: {self.id}: bad pattern: {exc_}") from None
        for kind, texts in (("positive", self.positive), ("negative", self.negative)):
            for t in texts:
                hit = bool(self.spans(t)) and not (self.skip_line and self.skip_line.search(t))
                if hit != (kind == "positive"):
                    raise CatalogError(f"{source}: {self.id}: {kind} fixture {t!r} "
                                       f"{'does not match' if kind == 'positive' else 'matches'}")

    def applies(self, path: str) -> bool:
        return (_any_glob(self._inc, path) and not _any_glob(self._exc, path)
                and not _any_glob(self._allow, path))

    def spans(self, text: str) -> list[tuple[int, int]]:
        if self.kind == "cidr":
            out = []
            for m in _QUAD_RE.finditer(text):
                try:
                    ip = ipaddress.ip_address(m.group(1))
                except ValueError:
                    continue
                if any(ip in n for n in self._nets if n.version == ip.version):
                    out.append(m.span())
            return out
        return [m.span() for m in self._re.finditer(text) if m.end() > m.start()]


class Catalog:
    def __init__(self, entries: list[Entry], overlay_loaded: bool, exempt: frozenset[str],
                 skip_allow: dict[str, frozenset[str]] | None = None):
        self.entries = entries
        self.skip_allow = skip_allow or {}  # path -> accepted sha256 values of a file the scan cannot read
        self.overlay_loaded = overlay_loaded
        self.exempt = exempt  # catalog files themselves are never scanned

    @property
    def notice(self) -> str | None:
        return None if self.overlay_loaded else PUBLIC_ONLY_NOTICE

    def scan_text(self, text: str, path: str, surface: str = "export",
                  only_lines: set[int] | None = None) -> list[Finding]:
        if surface not in SURFACES:
            raise CatalogError(f"unknown surface {surface!r}")
        if path in self.exempt:
            return []
        live = [e for e in self.entries if e.action[surface] != "ignore" and e.applies(path)]
        if not live:
            return []
        starts = [0] + [m.end() for m in re.finditer("\n", text)]
        out = []
        for e in live:
            for s, en in e.spans(text):
                line = bisect.bisect_right(starts, s)
                if only_lines is not None and line not in only_lines:
                    continue
                if e.skip_line is not None:
                    ls = starts[line - 1]
                    le = text.find("\n", ls)
                    if e.skip_line.search(text[ls:len(text) if le < 0 else le]):
                        continue
                shown = "" if e.cls == "secret-shape" else text[s:en][:80]
                out.append(Finding(path, line, e.id, e.cls, e.action[surface], shown, e.enforce))
        out.sort(key=lambda f: (f.line, f.id))
        return out

    def redact(self, text: str, path: str) -> str:
        """Replace every redact / rewrite-neutral export match. Leftmost match wins, the longer one at
        the same start (longest key wins), host matches are case-insensitive, all lab IPs become `<ip>`."""
        if path in self.exempt:
            return text
        cands = []
        for e in self.entries:
            if e.action["export"] in ("redact", "rewrite-neutral") and e.applies(path):
                cands += [(s, en, e.replacement) for s, en in e.spans(text)]
        if not cands:
            return text
        cands.sort(key=lambda c: (c[0], -(c[1] - c[0])))
        out, pos = [], 0
        for s, en, rep in cands:
            if s < pos:
                continue
            out += [text[pos:s], rep]
            pos = en
        out.append(text[pos:])
        return "".join(out)


def _embargo_overlay(root: Path) -> Path | None:
    here = Path(__file__).resolve().parent / "laiath_resolve.py"
    if here.is_file():
        try:
            spec = importlib.util.spec_from_file_location("laiath_resolve", here)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, "embargo_path", None)
            if fn is not None:
                p = fn(OVERLAY_REL, root)
                return Path(p) if p else None
        except Exception:  # resolver trouble must not change the scan; fall through to the plain check
            pass
    p = root / OVERLAY_PATH
    return p if (root / "embargo").is_dir() and p.is_file() else None


def _read(path: Path, origin: str) -> tuple[list[Entry], dict[str, frozenset[str]]]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise CatalogError(f"{path}: cannot read catalog: {e}") from None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise CatalogError(f"{path}: schema must be {SCHEMA}")
    if set(data) - {"schema", "entries", "scan_skip_allow"} or not isinstance(data.get("entries"), list):
        raise CatalogError(f"{path}: top level must be `schema`, a list `entries` and an optional list `scan_skip_allow`")
    skips: dict[str, frozenset[str]] = {}
    for r in data.get("scan_skip_allow") or []:
        hashes = r.get("sha256") if isinstance(r, dict) else None
        hashes = [hashes] if isinstance(hashes, str) else hashes
        if (not isinstance(r, dict) or not isinstance(r.get("path"), str) or not r.get("reason")
                or not isinstance(hashes, list) or not hashes
                or not all(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)):
            raise CatalogError(f"{path}: scan_skip_allow rows need path, reason and sha256 (64 hex, one or a list)")
        skips[r["path"]] = skips.get(r["path"], frozenset()) | frozenset(hashes)
    return [Entry(r, origin, str(path)) for r in data["entries"]], skips


def load(root, overlay: bool = True, quiet: bool = False) -> Catalog:
    """Merge the public catalog with the overlay when present. A missing public catalog or any
    malformed file raises CatalogError (fail closed). No overlay: public rules only; the single
    notice line goes to stderr unless quiet."""
    root = Path(root)
    pub = root / PUBLIC_REL
    if not pub.is_file():
        raise CatalogError(f"{pub}: public catalog missing")
    entries, skips = _read(pub, "public")
    exempt = {PUBLIC_REL}
    loaded = False
    if overlay:
        ov = _embargo_overlay(root)
        if ov is not None:
            more, more_skips = _read(ov, "overlay")
            entries += more
            skips.update(more_skips)
            exempt.add(OVERLAY_PATH)
            loaded = True
        elif not quiet:
            print(PUBLIC_ONLY_NOTICE, file=sys.stderr)
    seen = set()
    for e in entries:
        if e.id in seen:
            raise CatalogError(f"duplicate catalog id {e.id!r}")
        seen.add(e.id)
    return Catalog(entries, loaded, frozenset(exempt), skips)


def add_entry(root, raw: dict, overlay: str | None = None) -> Path:
    """Append one entry (text append, never reorders or rewrites the file), validate the whole
    catalog and the entry's fixtures; on any error the file is restored and CatalogError raised."""
    root = Path(root)
    overlay = overlay or ("internal" if (root / "embargo").is_dir() else "public")
    if overlay not in ("internal", "public"):
        raise CatalogError("overlay must be internal or public")
    path = root / (OVERLAY_PATH if overlay == "internal" else PUBLIC_REL)
    raw = dict(raw)
    raw.setdefault("owner", "harness")
    raw.setdefault("added", datetime.date.today().isoformat())
    Entry(raw, "overlay" if overlay == "internal" else "public", "new entry")  # schema + fixtures
    if path.is_file():
        old = path.read_text(encoding="utf-8")
    else:
        if not path.parent.is_dir():
            raise CatalogError(f"{path.parent}: directory missing")
        old = f"schema: {SCHEMA}\nentries:\n"
    base = re.sub(r"(?m)^entries:\s*\[\]\s*$", "entries:", old).rstrip("\n")
    body = yaml.safe_dump([raw], sort_keys=False, default_flow_style=False, allow_unicode=True, width=10**6)
    m = re.search(r"(?m)^entries:[ \t]*\n([ \t]*)- ", base)
    pad = m.group(1) if m else "  "  # follow the indent of the existing list
    new = base + "\n" + "".join(pad + ln if ln.strip() else ln for ln in body.splitlines(True))
    path.write_text(new, encoding="utf-8")
    try:
        load(root, overlay=True, quiet=True)
    except CatalogError:
        if path.is_file() and old:
            path.write_text(old, encoding="utf-8")
        raise
    return path
