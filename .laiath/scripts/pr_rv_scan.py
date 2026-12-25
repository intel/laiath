#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pr-review R3 helper: mechanical RV candidates over the added lines of pr.diff (plan.md section 7).

Usage: python .laiath/scripts/pr_rv_scan.py <task_dir>
Reads <task>/pr.diff, <task>/pr-intake.json (C1) and, for RV-6, <task>/impact.json (C3, source M4).
Writes <task>/rv-candidates.txt, one line per hit (also printed):
  RV-CANDIDATE RVC-<n> RV-<n> <file:line> <snippet>      (check answers it: FINDING or RV-DISMISSED)
  RV-AUTO      RVC-<n> RV-<n> <file:line> <snippet>      (RV-1, RV-13: check copies it as a FINDING, severity fixed)
Report only; no subprocess, no network."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pr_impact

REPO = Path(__file__).resolve().parents[2]

# Crate tier table: crate (without the `laiath-` prefix) -> LAIATH crates it may depend on.
# Source: docs/architecture/authoritative-architecture.md section 2.0 (crate tier table, "a crate may only depend
# on crates strictly lower in the stack"). laiath-core and laiath-engine-base are logically one crate. The
# standalone laiath-model crate is a leaf (disambiguation note under the table). laiath-test-* are exempt
# (may be [dev-dependencies] of any member), so they never appear here.
_L4_DEPS = {"model", "kernels", "cache", "sampling", "runtime", "engine-abi", "grammar", "core", "engine-base"}
TIERS: dict[str, set[str]] = {
    "api": _L4_DEPS,
    "bench": _L4_DEPS - {"engine-abi"},
    "engine": _L4_DEPS,
    "core": _L4_DEPS,
    "engine-base": _L4_DEPS,
    "engine-abi": set(),
    "runtime": {"cache"},
    "cache": set(),
    "sampling": set(),
    "grammar": {"model"},
    "kernels": set(),
    "model": set(),
}
TEST_CRATE = re.compile(r"^laiath-test-")

ENGINE_CRATES = ("laiath-engine-base/", "laiath-engine/", "laiath-core/", "laiath-runtime/", "laiath-api/")
ARCH_STRS = r'"(?:qwen35moe|qwen35|gemma4|llama3)"'
# Dispatch locations where arch names are legitimate (plan.md RV-3 / RV-5).
ARCH_OK = re.compile(r"(model/arch|arches\.rs|model/config\.rs|/config\.rs)")
WEIGHTS_OK = re.compile(r"(weights|gguf)")

# One row per RV id. ext: file suffixes; scope: path regex the file must match (None = any); skip: path regex
# that excludes the file; tests: True = test files only, False = non-test files only; rx: regex over an added line.
ROWS: dict[str, dict] = {
    "RV-1": {"auto": True},  # handled by _scan_cargo_deps
    "RV-2": {"ext": (".rs",), "scope": ENGINE_CRATES, "skip": r"model/config\.rs", "tests": False,
             "rx": r"\b(head_dim|n_layers|n_layer|num_layers|vocab(?:_size)?|hidden(?:_size|_dim)?|n_heads|n_head)\b"
                   r"\s*(?:[:=]|==)\s*\d{2,}"},
    "RV-3": {"ext": (".rs",), "scope": None, "skip": ARCH_OK.pattern, "tests": False,
             "rx": ARCH_STRS + r'|"[^"]*\.gguf"'},
    "RV-4": {"ext": (".rs",), "scope": ENGINE_CRATES, "skip": None, "tests": False, "nocomment": True,
             "rx": r"\bconst\s+[A-Z][A-Z0-9_]*\s*:\s*(?:f32|f64|u\d+|i\d+|usize|isize)\s*=\s*-?[\d_.]+(?:e-?\d+)?\s*;"},
    "RV-5": {"ext": (".rs",), "scope": None, "skip": ARCH_OK.pattern, "tests": False,
             "rx": r"\barch(?:_str|_name)?\s*[!=]=\s*\"|matches!\(.*ModelArch::\w+|[!=]=\s*(?:\w+::)*ModelArch::\w+"},
    "RV-6": {"impact": True},  # needs impact.json M4
    "RV-8": {"ext": (".rs",), "scope": None, "skip": r"(layer_type|cache/src/)", "tests": False,
             "rx": r"\bmatch\s+[^{]*(?:layer_type|LayerType)|\b(?:layer\w*|il)\s*%\s*\d+"},
    "RV-9": {"ext": (".rs",), "scope": None, "skip": WEIGHTS_OK.pattern, "tests": False,
             "rx": r'"(?:blk\.|attn_|ffn_|token_embd|output_norm)'},
    "RV-10": {"ext": (".rs",), "scope": ("laiath-engine-base/", "laiath-engine/", "laiath-core/"), "skip": None,
              "tests": False, "rx": r"\bffi::|extern\s+\"C\""},
    "RV-11": {"ext": (".rs", "Cargo.toml"), "scope": None, "skip": None, "tests": False,
              "rx": r"\benv::var(?:_os)?\(\s*\"LAIATH_|default_value(?:_t)?\s*=|^\s*default\s*=\s*\["},
    "RV-12": {"ext": (".rs", ".py"), "scope": None, "skip": None, "tests": True,
              "rx": r"assert!\(\s*true\s*\)|\bassert\s+True\b|#\[ignore|pytest\.mark\.(?:skip|xfail)"},
    "RV-13": {"auto": True},  # from C1 harness_touched / grader_files
    "RV-14": {"ext": (".rs",), "scope": ENGINE_CRATES, "skip": None, "tests": False,
              "rx": r"\.unwrap\(\)|\.expect\(|\bpanic!\(|\blet\s+_\s*=|\.ok\(\)\s*;"},
    "RV-16": {"ext": (".rs", "Cargo.toml"), "scope": None, "skip": None, "tests": False,
              "rx": r"\benv::var(?:_os)?\(\s*\"LAIATH_"},  # plus Cargo [features] additions
}
REGISTRY_FILE = "docs/features/feature-registry.yaml"

_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*$")


def is_test_path(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return (bool(re.search(r"(^|/)(tests?|testing)/", path)) or name.endswith("_test.rs") or name == "tests.rs"
            or name.startswith(("test_", "_test_")) or name.endswith("_tests.rs"))


_HEADER_PREFIXES = ("index ", "old mode ", "new mode ", "deleted file mode ", "new file mode ", "similarity index ",
                    "dissimilarity index ", "rename from ", "rename to ", "copy from ", "copy to ")


def _block_paths(rest: str) -> tuple[str, str]:
    """(a_path, b_path) of a `diff --git a/<a> b/<b>` line (both without the prefix). Equal halves (no rename) split
    exactly; otherwise the first ` b/` splits (a mismatch with the `+++` path then fails closed)."""
    half = (len(rest) - 1) // 2
    if (len(rest) % 2 == 1 and rest[half] == " " and rest[:half].startswith("a/")
            and rest[half + 1:].startswith("b/") and rest[2:half] == rest[half + 3:]):
        return rest[2:half], rest[half + 3:]
    i = rest.find(" b/")
    if not rest.startswith("a/") or i < 0:
        raise ValueError(f"unparseable diff header: {rest!r}")
    return rest[2:i], rest[i + 3:]


def parse_diff(text: str, read_file=None, files: list[str] | None = None) -> dict:
    """path -> {"added": [(line, text, section)], "removed": [text]}. `read_file(path)` (optional) returns the
    new file's text so a Cargo.toml hunk can find its [section] above the hunk. Lines are split on "\n" only
    (FF/VT/FS/NEL/U+2028/CR inside a PR line never start a header). `files` (optional, the intake file list):
    a header path outside it raises ValueError (fail closed). Hunks are counted: while a hunk has lines left every
    line is content (a `++ ` / `-- ` content line is never a header and never dropped); a header form is accepted
    only outside a hunk; a count mismatch or a truncated hunk raises ValueError."""
    allowed = set(files) if files is not None else None
    files = {}
    cur = None
    blk = None  # {"a": path, "b": path, "minus": str | None, "plus": bool}
    ln = 0
    section = None
    old_left = new_left = 0
    can_nonl = False  # the previous line was hunk content: a `\ No newline at end of file` line may follow
    prev_minus = False
    for raw in text.split("\n"):
        if raw.endswith("\r"):
            raw = raw[:-1]
        if old_left > 0 or new_left > 0:
            c = raw[:1]
            body = raw[1:]
            if c == " " and old_left > 0 and new_left > 0:
                old_left -= 1
                new_left -= 1
                s = _SECTION.match(body)
                if s:
                    section = s.group(1)
                ln += 1
            elif c == "-" and old_left > 0:
                old_left -= 1
                if cur is not None:
                    files[cur]["removed"].append(body)
            elif c == "+" and new_left > 0:
                new_left -= 1
                s = _SECTION.match(body)
                if s:
                    section = s.group(1)
                if cur is not None:
                    files[cur]["added"].append((ln, body, section))
                ln += 1
            elif c == "\\" and can_nonl:
                can_nonl = False
                continue
            else:
                raise ValueError(f"hunk count mismatch in {cur}: {raw!r}")
            can_nonl = True
            continue
        if raw.startswith("\\") and can_nonl:
            can_nonl = False
            continue
        can_nonl = False
        was_minus, prev_minus = prev_minus, False
        if raw == "":
            continue
        if raw.startswith("diff --git"):
            if '"' in raw:
                raise ValueError(f"quoted diff path: {raw}")
            a_path, b_path = _block_paths(raw[len("diff --git "):])
            blk = {"a": a_path, "b": b_path, "minus": None, "plus": False}
            cur = None
            continue
        if raw.startswith(("Binary files ", "GIT binary patch")):
            raise ValueError(f"binary diff for {cur}: {raw}")
        if blk is None:
            raise ValueError(f"line before the first diff header: {raw!r}")
        if raw.startswith("--- "):
            p = raw[4:].strip()
            if p.startswith('"'):
                raise ValueError(f"quoted diff path: {raw}")
            if p != "/dev/null" and p != "a/" + blk["a"]:
                raise ValueError(f"--- path {p!r} differs from the diff --git block {blk['a']!r}")
            blk["minus"] = p
            prev_minus = True
            continue
        if raw.startswith("+++ "):
            p = raw[4:].strip()
            if p.startswith('"'):
                raise ValueError(f"quoted diff path: {raw}")
            if not was_minus:
                raise ValueError(f"+++ line not directly after a --- line: {raw!r}")
            if p == "/dev/null":
                if blk["minus"] != "a/" + blk["a"]:
                    raise ValueError(f"+++ /dev/null without a deleted --- a/ path: {raw!r}")
                cur = None
            elif p == "b/" + blk["b"]:
                cur = blk["b"]
                if allowed is not None and cur not in allowed:
                    raise ValueError(f"diff path not in the intake file list: {cur!r}")
                files.setdefault(cur, {"added": [], "removed": []})
            else:
                raise ValueError(f"+++ path {p!r} differs from the diff --git block {blk['b']!r}")
            blk["plus"] = True
            continue
        if raw.startswith(_HEADER_PREFIXES):
            continue
        hc = pr_impact.hunk_counts(raw) if raw.startswith("@@") else None
        if hc is not None and blk["plus"]:
            ln, old_left, new_left, _ctx = hc
            section = None
            if cur is not None and cur.endswith("Cargo.toml") and read_file:
                src = read_file(cur)
                if src:
                    for prev in reversed(src.split("\n")[: ln - 1]):
                        s = _SECTION.match(prev)
                        if s:
                            section = s.group(1)
                            break
            continue
        raise ValueError(f"unexpected line outside a hunk: {raw!r}")
    if old_left > 0 or new_left > 0:
        raise ValueError(f"truncated hunk in {cur}")
    return files


def _crate_of(path: str):
    m = re.search(r"(?:^|/)crates/(?:laiath-)?([a-z][a-z-]*)/", path)
    return m.group(1) if m else None


def _scan_cargo_deps(path: str, info: dict):
    """RV-1: added `laiath-*` dependency in a [dependencies] / [build-dependencies] section that the tier table
    does not allow for the crate that owns this Cargo.toml."""
    owner = _crate_of(path)
    if owner not in TIERS:
        return
    for ln, body, section in info["added"]:
        sec = section or "dependencies"
        dep = None
        m = re.match(r"^\s*(laiath-[a-z0-9-]+)\s*(?:=|\.)", body)
        if m and re.search(r"(^|\.)(build-)?dependencies$", sec):
            dep = m.group(1)
        else:
            h = re.match(r"^\[(?:target\.[^\]]*\.)?(?:build-)?dependencies\.(laiath-[a-z0-9-]+)\]", body.strip())
            if h:
                dep = h.group(1)
        if not dep or TEST_CRATE.match(dep):
            continue
        name = dep[len("laiath-"):]
        if name not in TIERS or name == owner or name not in TIERS[owner]:
            yield ln, f"laiath-{owner} -> {dep}: not allowed by the section 2.0 tier table"


def _applies(row: dict, path: str) -> bool:
    if not any(path.endswith(e) for e in row["ext"]):
        return False
    if row["tests"] != is_test_path(path):
        return False
    if row.get("scope") and not any(s in path for s in row["scope"]):
        return False
    if row.get("skip") and re.search(row["skip"], path):
        return False
    return True


def _snip(s: str) -> str:
    s = " ".join(s.split())
    return s if len(s) <= 120 else s[:117] + "..."


def _arch_strs_rx(read_file) -> str:
    """RV-3 arch-string alternation from the worktree's `from_arch_str` arms; today's literals if config.rs is absent."""
    text = read_file(pr_impact.CONFIG_REL) if read_file else None
    strs = sorted({re.escape(s) for s, _ in pr_impact.arch_arms(text or "")}, key=lambda x: (-len(x), x))
    return '"(?:' + "|".join(strs) + ')"' if strs else ARCH_STRS


def scan(diff_text: str, intake: dict | None = None, impact: dict | None = None, read_file=None) -> list[tuple]:
    """Return [(kind, rv, file, line, snippet)], kind in RV-CANDIDATE / RV-AUTO, in a stable order."""
    intake = intake or {}
    files = parse_diff(diff_text, read_file, intake.get("files"))
    rv3_rx = _arch_strs_rx(read_file) + r'|"[^"]*\.gguf"'
    hits: list[tuple] = []
    for path, info in files.items():
        if path.endswith("Cargo.toml") and not is_test_path(path):
            for ln, snip in _scan_cargo_deps(path, info):
                hits.append(("RV-AUTO", "RV-1", path, ln, snip))
        removed = info["removed"]
        for rv, row in ROWS.items():
            if rv == "RV-16" or "rx" not in row or not _applies(row, path):  # RV-16: registry-aware block below
                continue
            rx = re.compile(rv3_rx if rv == "RV-3" else row["rx"])
            for ln, body, section in info["added"]:
                code = body.split("//", 1)[0] if row.get("nocomment") else body
                if row.get("nocomment") and "//" in body and not code.strip():
                    continue
                stripped = body.strip()
                if rv != "RV-12" and (stripped.startswith("//") or (stripped.startswith("#") and not stripped.startswith("#["))):
                    continue
                if not rx.search(code):
                    continue
                snip = _snip(body)
                if rv == "RV-11" and rx.search(code) and any(rx.search(r) for r in removed) \
                        and re.search(r"default", body):
                    snip = "[changed-default] " + snip
                hits.append(("RV-CANDIDATE", rv, path, ln, snip))
        # RV-16: a new Cargo feature / LAIATH_ env knob with no registry file in the same diff.
        if REGISTRY_FILE not in files and not is_test_path(path):
            if path.endswith("Cargo.toml"):
                for ln, body, section in info["added"]:
                    if section == "features" and re.match(r"^\s*[A-Za-z0-9_-]+\s*=", body):
                        hits.append(("RV-CANDIDATE", "RV-16", path, ln, _snip(body) + " [no registry row in diff]"))
            elif path.endswith(".rs"):
                for ln, body, section in info["added"]:
                    if re.search(ROWS["RV-16"]["rx"], body):
                        hits.append(("RV-CANDIDATE", "RV-16", path, ln, _snip(body) + " [no registry row in diff]"))
    # RV-6: a changed file that M4 maps to >= 2 arches.
    changed = set(files)
    arches: dict[str, set] = {}
    first_ev: dict[str, int] = {}
    for item in (impact or {}).get("items", []):
        if "M4" not in item.get("sources", []) or item.get("kind") == "feature":
            continue
        arch = str(item.get("key", "")).split(":", 1)[0]
        for ev in item.get("evidence", []):
            f, _, ln = str(ev).rpartition(":")
            f = f or str(ev)
            if f in changed:
                arches.setdefault(f, set()).add(arch)
                first_ev.setdefault(f, int(ln) if ln.isdigit() else 1)
    for f in sorted(arches):
        if len(arches[f]) >= 2:
            hits.append(("RV-CANDIDATE", "RV-6", f, first_ev[f],
                         "shared file reaches arches " + ",".join(sorted(arches[f]))))
    # RV-13: harness / grader files (C1).
    if intake.get("harness_touched"):
        graders = intake.get("grader_files") or []
        for g in graders:
            hits.append(("RV-AUTO", "RV-13", g, 1, "harness/CI/grader file in the PR"))
        if not graders:
            hits.append(("RV-AUTO", "RV-13", "pr-intake.json", 1, "harness_touched true"))
    return hits


def render(hits: list[tuple]) -> list[str]:
    return [f"{kind} RVC-{i} {rv} {path}:{ln} {snip}" for i, (kind, rv, path, ln, snip) in enumerate(hits, 1)]


def _load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: pr_rv_scan.py <task_dir>", file=sys.stderr)
        return 2
    task = Path(argv[1])
    if not task.is_dir():
        task = REPO / argv[1]
    diff = task / "pr.diff"
    if not diff.is_file():
        print(f"pr_rv_scan: {diff} missing (run pr_review.py intake first)", file=sys.stderr)
        return 2
    intake = _load(task / "pr-intake.json") or {}
    impact = _load(task / "impact.json")
    wt = intake.get("worktree")

    def read_file(rel: str):
        if not wt:
            return None
        try:
            return (Path(wt) / rel).read_text(encoding="utf-8")
        except OSError:
            return None

    try:
        lines = render(scan(diff.read_bytes().decode("utf-8", "replace"), intake, impact, read_file))
    except ValueError as e:
        stale = task / "rv-candidates.txt"
        if stale.exists():
            stale.unlink()
        print(f"pr_rv_scan: unparsable diff ({e}); failing closed", file=sys.stderr)
        return 2
    (task / "rv-candidates.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    for line in lines:
        print(line)
    print(f"pr_rv_scan: {len(lines)} candidate(s) -> {task / 'rv-candidates.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
