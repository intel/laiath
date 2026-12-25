#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Pre-Push Harness Integration Check — PreToolUse Hook for Bash

Intercepts `git push`, `gh pr create` and `gh pr edit` commands.

Checks:
0. Executables outside embargo/ → block (the in-repo binary guard, .laiath/scripts/binary_guard.py).
1. Files inside .harness/skills/definitions/ (or embargo/.harness/skills/definitions/)
   that are NOT registered in .harness/INDEX.md (or the embargo index) → block.
2. New/modified doc-like files (.md, .yaml, .txt, .rst) OUTSIDE the harness
   skill tree → block, asking the user whether to track as a skill.

3. Task-local ids (`d-` decision ids, `HG-<n>`, `WP<n>` ...) in the added lines and commit messages
   against the base ref, and in a `gh pr create|edit` title or body (.laiath/scripts/ref_lint.py).
   Fails open when the checker is missing; a missing base ref prints a visible WARN.
4. References that differ between the internal and the open-source checkout, in the added lines against the
   base ref (.laiath/scripts/scan_refs.py --diff <base> --surface prepush; rollout env LAIATH_OSS_SCAN_ROLLOUT,
   default block on this surface). Fails open only when the scanner file is absent; a catalog error or a
   scanner timeout denies.

The base ref comes from .laiath/scripts/laiath_resolve.py (env, worktree.yaml, git detection).

Scope: only files that are about to be pushed (committed-not-pushed + staged).

Hook input  (stdin JSON): { "tool_name": "Bash", "tool_input": { "command": "..." } }
Hook output (stdout JSON):
  - Pass:  prints nothing (a `decision` key on a pass would grant permission)
  - Block: { "hookSpecificOutput": { "hookEventName": "PreToolUse",
                                     "permissionDecision": "deny",
                                     "permissionDecisionReason": "<what was blocked plus the exact
                                                                 recovery steps, for the agent>" } }
"""

import json
import os
import re
import subprocess
import sys

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(
            sys.stdout.detach(), encoding="utf-8", errors="replace"
        )

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, system_cap
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR pre-push-harness-check helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "pre-push-harness-check"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PUSH_PATTERNS = [
    re.compile(r"\bgit\s+push\b"),
    re.compile(r"\bgh\s+pr\s+(?:create|edit)\b"),
]

# Self-contained references (docs/harness/self-contained-references.md): checker and its base ref.
# REF_BASE is only the fallback; resolve_ref_base() asks .laiath/scripts/laiath_resolve.py.
REF_BASE = "origin/main"

# Seconds the open-source reference scan of the pushed diff may run before the push is denied (fail closed).
SCAN_TIMEOUT_S = 90

# Instruction-file edit guard: one table (instruction-edit-tests.json) maps changed instruction paths to tests and docs.
HOOKS_DIR = os.path.dirname(os.path.abspath(__file__))
INSTRUCTION_TABLE = os.path.join(HOOKS_DIR, "instruction-edit-tests.json")
BUDGET_MANIFEST = os.path.join(HOOKS_DIR, "injection-budget.json")
RUN_TEST_CMD = "python3 .claude/hooks/tests/run_tests.py --file "
PYTEST_CMD = "python3 -m pytest -q "

# Extensions that look like documentation / knowledge material
DOC_EXTENSIONS = {".md", ".yaml", ".yml", ".txt", ".rst"}

# Directories to IGNORE when scanning for untracked docs
# (these are infra/config, not knowledge)
IGNORED_PREFIXES = (
    ".claude/",
    ".laiath/",
    ".harness/",
    ".github/",
    ".vscode/",
    "node_modules/",
    "target/",
    "laiath/crates/laiath-grammar/tests/fixtures/",
)

# Index split: skill IDs may be registered in the global INDEX.md OR in the
# kernel-only INDEX-kernel.md (kernel-design-impl agent's index). A skill yaml
# counts as registered if its S-ID appears in EITHER file.
TRACKED_PATTERNS = {
    ".harness/skills/definitions/": {
        "indexes": [".harness/INDEX.md", ".harness/INDEX-kernel.md"],
        "id_regex": re.compile(r"^id:\s*(S-\d+)", re.MULTILINE),
    },
    # Closed-source overlay (embargo/README.md): mirrored definitions tree,
    # registered in the mirrored embargo indexes.
    "embargo/.harness/skills/definitions/": {
        "indexes": ["embargo/.harness/INDEX.md", "embargo/.harness/INDEX-kernel.md"],
        "id_regex": re.compile(r"^id:\s*(S-\d+)", re.MULTILINE),
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class HarnessCheckTimeout(Exception):
    """
    Raised when a git subprocess the gate depends on times out.

    This is a hard-enforcement gate: "I could not verify the push is safe" must
    be treated exactly like "I found a violation", never like "nothing to
    report". Swallowing subprocess.TimeoutExpired in a bare `except Exception`
    made get_unpushed_files() return an empty/partial list, which reads
    downstream as "no violations" and lets the push through unchecked.
    """


def find_repo_root(start: str) -> str:
    p = os.path.normpath(os.path.abspath(start))
    for _ in range(20):
        if os.path.exists(os.path.join(p, ".git")):  # file in a git worktree
            return p
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return os.path.normpath(os.path.abspath(start))


def _glob_re(glob: str):
    """Regex of a path glob: `**` crosses directories, `*` stays inside one."""
    out, i = "", 0
    while i < len(glob):
        if glob.startswith("**", i):
            out, i = out + ".*", i + 2
        elif glob[i] == "*":
            out, i = out + "[^/]*", i + 1
        else:
            out, i = out + re.escape(glob[i]), i + 1
    return re.compile(out + r"\Z")


def instruction_tests(changed_paths) -> list:
    """[(tests, docs)] for each table row that a changed path matches; [] when the table is unreadable."""
    try:
        with open(INSTRUCTION_TABLE, encoding="utf-8") as fh:
            rows = json.load(fh)["rows"]
        with open(BUDGET_MANIFEST, encoding="utf-8") as fh:
            budget = {h["hook"]: h.get("verified_by") for h in json.load(fh).get("hooks", [])}
    except (OSError, ValueError, KeyError):
        return []
    paths = [p.replace("\\", "/") for p in changed_paths]
    result = []
    for row in rows:
        pats = [_glob_re(g) for g in row.get("globs", [])]
        hit = [p for p in paths if any(r.match(p) for r in pats)]
        if not hit:
            continue
        tests = list(row.get("tests", []))
        if row.get("tests_from_budget"):
            for p in hit:
                test = budget.get(os.path.basename(p))
                if test and test not in tests:
                    tests.append(test)
        if tests:
            result.append((tests, list(row.get("docs", []))))
    return result


def instruction_lines(changed_paths) -> list:
    """One command line per test, then one `DOC:` line per doc, duplicates dropped. A manifest key runs through
    `run_tests.py --file`; a `.laiath/scripts/tests` file is not a manifest key and runs with plain pytest."""
    tests, docs = [], []
    for t, d in instruction_tests(changed_paths):
        tests += [x for x in t if x not in tests]
        docs += [x for x in d if x not in docs]
    return [(PYTEST_CMD if t.startswith(".laiath/") else RUN_TEST_CMD) + t for t in tests] + [f"DOC: {d}" for d in docs]


def with_instruction_tests(reason: str, changed_files) -> str:
    """Append the instruction-file test commands to a deny text while it stays within 1300 bytes."""
    lines = instruction_lines(changed_files)
    if not lines:
        return reason
    text = reason + "\nDETAIL: instruction files are in this push; run before the commit:"
    for ln in lines:
        nxt = text + "\nRUN: " + ln if ln.startswith("python3") else text + "\n" + ln
        if len(nxt.encode("utf-8")) > 1300:
            break
        text = nxt
    return text


def is_push_command(command: str) -> bool:
    return any(p.search(command) for p in PUSH_PATTERNS)


def get_unpushed_files(repo_root: str) -> list[str]:
    """
    Get files that will leave the local machine on push:
      - commits on current branch not yet on the remote tracking branch
      - staged changes (will be committed before push in typical workflow)

    Raises HarnessCheckTimeout if any git call times out — the caller must fail
    closed rather than treat a partial/empty list as "no violations".
    """
    files: set[str] = set()

    # 1. Find the remote tracking branch
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
            cwd=repo_root, capture_output=True, text=True, timeout=4,
        )
        if result.returncode == 0:
            upstream = result.stdout.strip()
        else:
            upstream = None
    except subprocess.TimeoutExpired:
        raise HarnessCheckTimeout("git rev-parse @{u}")
    except Exception:
        upstream = None

    # 2. Committed-but-not-pushed files
    if upstream:
        try:
            result = subprocess.run(
                ["git", "diff", "--name-only", "--diff-filter=AM",
                 f"{upstream}...HEAD"],
                cwd=repo_root, capture_output=True, text=True, timeout=4,
            )
            if result.returncode == 0:
                files.update(
                    f.strip() for f in result.stdout.strip().splitlines() if f.strip()
                )
        except subprocess.TimeoutExpired:
            raise HarnessCheckTimeout(f"git diff {upstream}...HEAD")
        except Exception:
            pass

    # 3. Staged (will likely be committed right before push)
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=AM", "--cached"],
            cwd=repo_root, capture_output=True, text=True, timeout=4,
        )
        if result.returncode == 0:
            files.update(
                f.strip() for f in result.stdout.strip().splitlines() if f.strip()
            )
    except subprocess.TimeoutExpired:
        raise HarnessCheckTimeout("git diff --cached")
    except Exception:
        pass

    return list(files)


def _load_resolver(repo_root: str):
    """The resolver module .laiath/scripts/laiath_resolve.py, or None when the file is absent or broken."""
    script = os.path.join(repo_root, ".laiath", "scripts", "laiath_resolve.py")
    if not os.path.isfile(script):
        return None
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_laiath_resolve", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


def _index_path(rel: str, repo_root: str) -> str:
    """Absolute path of an index file; an `embargo/...` index goes through the resolver so it is read only
    when the overlay exists (the old probe is the fallback when the resolver file is absent)."""
    if rel.replace("\\", "/").startswith("embargo/"):
        mod = _load_resolver(repo_root)
        if mod is not None:
            try:
                hit = mod.embargo_path(rel.split("/", 1)[1], repo_root)
                return str(hit) if hit else ""
            except Exception:
                pass
    return os.path.join(repo_root, rel)


def resolve_ref_base(repo_root: str) -> str:
    """`<remote>/<branch>` of the base ref; REF_BASE when the resolver is absent."""
    mod = _load_resolver(repo_root)
    if mod is not None:
        try:
            remote, branch, _src = mod.base_ref(repo_root)
            return f"{remote}/{branch}"
        except Exception:
            pass
    return REF_BASE


def check_file_in_index(file_path: str, repo_root: str) -> tuple[bool, str]:
    """
    For files inside a tracked prefix (currently .harness/skills/definitions/),
    check if registered in the corresponding INDEX.

    Returns (is_indexed, category).  category="" means "not a tracked prefix".
    With no tracked prefixes the function short-circuits to (True, "").
    """
    normalized = file_path.replace("\\", "/")

    for prefix, config in TRACKED_PATTERNS.items():
        if not normalized.startswith(prefix):
            continue

        # INDEX itself is always OK (global or kernel split)
        if normalized.endswith("INDEX.md") or normalized.endswith("INDEX-kernel.md"):
            return True, ""

        # Concatenate every index file's content — a skill is registered if it
        # appears in any of them (global INDEX.md or kernel INDEX-kernel.md).
        index_content = ""
        for rel in config["indexes"]:
            index_path = _index_path(rel, repo_root)
            if os.path.isfile(index_path):
                with open(index_path, "r", encoding="utf-8", errors="replace") as f:
                    index_content += f.read() + "\n"
        if not index_content:
            return False, prefix.strip("/").split("/")[-1]

        # --- skill YAML ---
        if prefix.endswith(".harness/skills/definitions/"):
            full_path = os.path.join(repo_root, file_path)
            if os.path.isfile(full_path):
                with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                # Tombstone YAMLs are deliberately unregistered. They mark a
                # slash command that is invokable by the user only and must
                # NOT surface in agent skill discovery. The `status:
                # user-only-not-indexed` field is the documented sentinel.
                if re.search(
                    r"^status:\s*user-only-not-indexed\s*$",
                    content, re.MULTILINE,
                ):
                    return True, "skill"
                match = config["id_regex"].search(content)
                # Match a real INDEX row (`| S-NNN |`), not a bare substring —
                # otherwise S-31 would "match" because S-310/S-311 contain it.
                if match and re.search(
                    r"(?m)^\|\s*" + re.escape(match.group(1)) + r"\s*\|",
                    index_content,
                ):
                    return True, "skill"
            basename = os.path.basename(file_path).replace(".yaml", "")
            if basename in index_content:
                return True, "skill"
            return False, "skill"

    return True, ""


def _referenced_by_skill_source(file_path: str, repo_root: str) -> bool:
    """
    True if the file is named by a `source:` OR `sources:` frontmatter
    field in any .harness/skills/definitions/**/*.yaml manifest.

    `source:` (singular, scalar) — the primary long-form the skill
    manifest points at. Example: `source: .harness/skills/foo.md`.

    `sources:` (plural, YAML list) — additional ancillary files the
    skill indirectly covers (canonical yaml, rendered md, per-run
    audit artefacts). Example:
        sources:
          - ext_bench/manifest.yaml
          - ext_bench/MANIFEST.md
          - ext_bench/reports/*-ext-bench-*.md      # glob supported

    The `sources:` entries support fnmatch-style globs so timestamped
    audit files (e.g. `20260419T174312Z-ext-bench-sglang.md`) can all
    register under one rule without the skill manifest growing on every run.

    This indirectly-indexed case covers long-form design docs and
    harness-internal audit trails (ext_bench/manifest.yaml + friends)
    that are authoritatively pointed at from a skill YAML manifest.
    """
    import fnmatch

    normalized = file_path.replace("\\", "/")

    def _check_source_in_text(text: str, target: str) -> bool:
        """Return True if text's frontmatter source:/sources: fields match target."""
        if not text.startswith("---"):
            return False
        end = text.find("\n---", 3)
        fm = text[:end] if end >= 0 else text[:2048]
        m = re.search(r"^source:\s*(.+)$", fm, re.MULTILINE)
        if m:
            src = m.group(1).strip().strip('"').strip("'").replace("\\", "/")
            if src == target or fnmatch.fnmatch(target, src):
                return True
        sm = re.search(r"^sources:\s*\n((?:\s+-\s.+\n?)+)", fm, re.MULTILINE)
        if sm:
            for line in sm.group(1).splitlines():
                stripped = line.strip()
                if not stripped.startswith("-"):
                    continue
                entry = stripped[1:].strip().strip('"').strip("'").replace("\\", "/")
                if entry == target or fnmatch.fnmatch(target, entry):
                    return True
        return False

    # Scan .harness/skills/definitions/**/*.yaml — skill YAML manifests
    # whose `source:` field points at the long-form skill .md file.
    hdir = os.path.join(repo_root, ".harness", "skills", "definitions")
    if os.path.isdir(hdir):
        for root, _, names in os.walk(hdir):
            for name in names:
                if not name.endswith(".yaml"):
                    continue
                full = os.path.join(root, name)
                try:
                    with open(full, "r", encoding="utf-8", errors="replace") as f:
                        head = f.read(2048)
                except OSError:
                    continue
                if _check_source_in_text(head, normalized):
                    return True

    return False


def is_untracked_doc(file_path: str, repo_root: str = "") -> bool:
    """
    True if the file looks like a doc/skill candidate that lives outside
    the harness skill tree AND is not indirectly indexed via a skill
    YAML manifest's `source:` frontmatter.
    """
    normalized = file_path.replace("\\", "/")
    _, ext = os.path.splitext(normalized)
    if ext.lower() not in DOC_EXTENSIONS:
        return False
    for prefix in IGNORED_PREFIXES:
        if normalized.startswith(prefix):
            return False
    # Indirectly indexed: long-form doc pointed at by a skill YAML's
    # `source:` field. Skip if repo_root unknown (backward compat).
    if repo_root and _referenced_by_skill_source(normalized, repo_root):
        return False
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        input_data = json.loads(_raw)
    except Exception as e:
        hook_error(NAME, e, None, "open")
    try:
        _run(input_data)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, input_data, "open")


def _run(input_data):
    fault_point(NAME)
    if input_data.get("tool_name") != "Bash":
        return

    command = input_data.get("tool_input", {}).get("command", "")
    if not is_push_command(command):
        return

    # --- It's a push/PR command — run checks ---
    repo_root = find_repo_root(os.getcwd())
    try:
        changed_files = get_unpushed_files(repo_root)
    except HarnessCheckTimeout as exc:
        # FAIL CLOSED. The check could not run, so we cannot claim the push is
        # safe — block with the same decision/reason mechanism used for a real
        # violation, with the decision/reason record.
        record_deny(NAME, "deny", input_data, f"[HARNESS] pre-push harness check could not complete ({exc})")
        json.dump({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": repeat_form(NAME, input_data, build_timeout_reason(exc)),
            },
        }, sys.stdout)
        return

    binaries = find_embargo_binaries(changed_files, repo_root)
    if binaries:
        record_deny(NAME, "deny", input_data,
                    f"[HARNESS] {len(binaries)} executable file(s) outside embargo/")
        json.dump({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": repeat_form(NAME, input_data, with_instruction_tests(build_binary_reason(binaries), changed_files)),
            },
        }, sys.stdout)
        return

    ref_hits = find_ref_hits(command, repo_root)
    if ref_hits:
        record_deny(NAME, "deny", input_data, f"[HARNESS] {len(ref_hits)} task-local reference(s) in durable text")
        json.dump({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": repeat_form(NAME, input_data, with_instruction_tests(build_ref_reason(ref_hits), changed_files)),
            },
        }, sys.stdout)
        return

    scan_verdict, scan_lines = oss_scan_step(command, repo_root)
    if scan_verdict == "deny":
        record_deny(NAME, "deny", input_data, f"[HARNESS] open-source reference scan: {len(scan_lines)} line(s)")
        json.dump({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": repeat_form(NAME, input_data, build_scan_reason(scan_lines)),
            },
        }, sys.stdout)
        return

    unindexed: list[tuple[str, str]] = []      # (path, "skill")

    for f in changed_files:
        indexed, category = check_file_in_index(f, repo_root)
        if not indexed and category:
            unindexed.append((f, category))

    if not unindexed:
        if scan_verdict == "warn":
            # A visible notice on a pass: context only, no permissionDecision (a decision key would grant permission).
            json.dump({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                              "additionalContext": "\n".join(scan_lines)}}, sys.stdout)
        return

    # --- Build instructions for skill-INDEX registration (only) ---
    # The legacy "untracked doc" check was retired in the H-KMA refactor
    # (HLD-2026-KMS-002, Step 1): docs/ is no longer a master-indexed tree,
    # so general doc-like files under docs/ are not required to register
    # anywhere on push. Only skill registration in .harness/INDEX.md remains.
    record_deny(NAME, "deny", input_data,
                f"[HARNESS] {len(unindexed)} file(s) inside .harness/skills/definitions/ not registered in INDEX")
    json.dump({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": repeat_form(NAME, input_data, with_instruction_tests(build_unindexed_reason(
                unindexed, scan_lines if scan_verdict == "warn" else []), changed_files)),
        },
    }, sys.stdout)


def find_embargo_binaries(changed_files, repo_root: str) -> list:
    """Executables among the files to push that sit outside embargo/ (embargo/README.md), found by the
    in-repo binary guard <repo_root>/.laiath/scripts/binary_guard.py. [] when that file is absent."""
    script = os.path.join(repo_root, ".laiath", "scripts", "binary_guard.py")
    if not os.path.isfile(script):
        return []
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("_embargo_binary_guard", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.find_violations(Path(repo_root), list(changed_files))


def _load_ref_lint(repo_root: str):
    script = os.path.join(repo_root, ".laiath", "scripts", "ref_lint.py")
    if not os.path.isfile(script):
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("_ref_lint", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pr_text_args(command: str, repo_root: str) -> list[tuple[str, str]]:
    """(label, text) of --title, --body and --body-file of a `gh pr create|edit` command."""
    import shlex
    if not re.search(r"\bgh\s+pr\s+(?:create|edit)\b", command):
        return []
    toks = shlex.split(command)
    out = []
    flags = {"--title": "PR title", "-t": "PR title", "--body": "PR body", "-b": "PR body",
             "--body-file": "PR body file", "-F": "PR body file"}
    for i, tok in enumerate(toks):
        name, eq, val = tok.partition("=")
        if name not in flags:
            continue
        if not eq:
            if i + 1 >= len(toks):
                continue
            val = toks[i + 1]
        label = flags[name]
        if label == "PR body file":
            if val == "-":
                continue
            fp = val if os.path.isabs(val) else os.path.join(repo_root, val)
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    out.append((label, f.read()))
            except OSError:
                pass
        else:
            out.append((label, val))
    return out


def find_ref_hits(command: str, repo_root: str) -> list:
    """Task-local-id hits (path, line, term) in the push range or the PR text; [] (fail open) when the
    checker, the base ref or a command parse is missing (a missing base ref is reported by oss_scan_step)."""
    try:
        mod = _load_ref_lint(repo_root)
        if mod is None:
            return []
        hits = []
        base = resolve_ref_base(repo_root)
        if re.search(r"\bgit\s+push\b", command) and mod.ref_exists(base, repo_root):
            hits.extend(mod.log_hits(base, repo_root))
            hits.extend(mod.check_diff(base, repo_root))
        for label, text in _pr_text_args(command, repo_root):
            hits.extend((label, n, t) for _p, n, t in mod.scan_text(label, text))
        return hits
    except Exception:
        return []


def _ref_exists(base: str, repo_root: str) -> bool:
    try:
        r = subprocess.run(["git", "rev-parse", "--verify", "-q", base + "^{commit}"], cwd=repo_root,
                           capture_output=True, text=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False


def oss_scan_step(command: str, repo_root: str) -> tuple[str, list[str]]:
    """Open-source reference scan of the pushed diff: (verdict, lines), verdict pass | warn | deny.

    Only a `git push` is scanned. A missing base ref gives a visible WARN line (never silent). The scanner
    file absent -> pass (fail open); a scanner error (exit 2 or other) or a timeout -> deny (fail closed).
    The scanner reads LAIATH_OSS_SCAN_ROLLOUT itself (warn: findings are shown and pass; block: they deny).
    """
    if not re.search(r"\bgit\s+push\b", command):
        return "pass", []
    base = resolve_ref_base(repo_root)
    lines: list[str] = []
    if not _ref_exists(base, repo_root):
        lines.append(f"WARN: base ref {base} not found; the added-line scans of this push "
                     "(task-local ids, open-source references) were skipped. Fetch the base remote or set "
                     "LAIATH_BASE_REMOTE / LAIATH_BASE_BRANCH, then push again.")
        return "warn", lines
    script = os.path.join(repo_root, ".laiath", "scripts", "scan_refs.py")
    if not os.path.isfile(script):
        return "pass", []
    try:
        r = subprocess.run([sys.executable, script, "--diff", base, "--surface", "prepush", "--root", repo_root],
                           cwd=repo_root, capture_output=True, text=True, timeout=SCAN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "deny", [f"scan_refs timed out after {SCAN_TIMEOUT_S}s, the push cannot be verified"]
    except Exception as exc:
        return "deny", [f"scan_refs could not run: {type(exc).__name__}: {exc}"]
    out = [ln for ln in r.stdout.splitlines() if ln.startswith(("ref:", "skipped:"))]
    if r.returncode == 0:
        return ("warn", ["WARN: open-source reference findings (rollout warn, push not blocked):"] + out) if \
            any(ln.startswith("ref:") for ln in out) else ("pass", [])
    if r.returncode == 1:
        return "deny", out or ["scan_refs reported blocking findings"]
    err = (r.stderr.strip().splitlines() or ["no message"])[-1]
    return "deny", [f"scan_refs failed (exit {r.returncode}): {err}"]


def build_scan_reason(lines) -> str:
    """Deny text for the open-source reference scan, in the hook message contract (<= 1300 bytes)."""
    head = ("pre-push-harness-check: denied (oss-ref) \u2014 the added lines hold references that differ between "
            "the internal and the open-source checkout, or the scan could not run.")
    nxt = ("NEXT: for each ref: line, edit the file as the catalog entry's action says (docs/harness/"
           "open-source-parity-playbook.md), amend the unpushed commit and retry; for a scan error fix the "
           "catalog or the scanner named below.")
    stop = ("STOP: for a false positive report it and add a catalog exception; do not push by another route "
            "or switch LAIATH_OSS_SCAN_ROLLOUT yourself.")
    shown = list(lines)
    while True:
        more = [f"DETAIL: (+{len(lines) - len(shown)} more not listed)"] if len(shown) < len(lines) else []
        text = "\n".join([head, nxt, stop] + [f"FILE: {ln}" for ln in shown] + more)
        if len(text.encode("utf-8")) <= 1300 or len(shown) <= 1:
            return text
        shown.pop()


def build_ref_reason(hits) -> str:
    """Deny text for task-local ids in durable text, in the hook message contract (<= 1300 bytes)."""
    head = (f"pre-push-harness-check: denied (task-local-ref) \u2014 {len(hits)} task-local id(s) in text that "
            "outlives the task (added lines, commit messages or PR text).")
    nxt = ("NEXT: for each FILE line say the thing in words, or promote it to a doc under docs/ and cite the path, "
           "or drop it; amend the unpushed commit or edit the PR text, then retry.")
    stop = "STOP: history already pushed is not rewritten; if a hit is a false positive, report it, do not push by another route."
    shown = list(hits)
    while True:
        more = [f"DETAIL: (+{len(hits) - len(shown)} more not listed)"] if len(shown) < len(hits) else []
        text = "\n".join([head, nxt, stop] + [f"FILE: {p}:{n}: {t}" for p, n, t in shown] + more)
        if len(text.encode("utf-8")) <= 1300 or len(shown) <= 1:
            return text
        shown.pop()


def build_binary_reason(binaries) -> str:
    """Deny text for executables outside embargo/, in the hook message contract (<= 1300 bytes)."""
    head = (f"pre-push-harness-check: denied (embargo-binary) — {len(binaries)} executable file(s) "
            "outside embargo/ are in the push; executables must not reach the open-source tree.")
    nxt = ("NEXT: for each file run `git mv <path> embargo/<path>`, give its callers a fallback to "
           "embargo/<path> (embargo/README.md), commit, and retry the push.")
    stop = "STOP: if a file must stay public, report the blocked push; do not push by another route."
    shown = list(binaries)
    while True:
        more = [f"DETAIL: (+{len(binaries) - len(shown)} more not listed)"] if len(shown) < len(binaries) else []
        text = "\n".join([head, nxt, stop] + [f"FILE: {b}" for b in shown] + more)
        if len(text.encode("utf-8")) <= 1300 or len(shown) <= 1:
            return text
        shown.pop()


def build_timeout_reason(exc) -> str:
    """Deny text for the fail-closed timeout, in the hook message contract."""
    return "\n".join((
        f"pre-push-harness-check: denied (check-timeout) \u2014 the skill-INDEX registration check never ran: a git command timed out ({exc}).",
        "NEXT: re-run the push once the repo is responsive.",
        "DETAIL: an unverifiable push is blocked; verify by hand that every changed file under .harness/skills/definitions/ "
        "is registered in .harness/INDEX.md or .harness/INDEX-kernel.md.",
        "STOP: if the timeout repeats, report it; do not push by another route.",
    ))


def build_unindexed_reason(unindexed, notes=()) -> str:
    """Deny text for unregistered skill files, in the hook message contract; commands are trimmed to fit 1300 bytes.
    `notes` (the open-source scan WARN lines) are kept visible after the STOP line, each capped at 200 chars."""
    notes = [n[:200] for n in notes][:3]
    cmds = [f"/laiath:add-skill-or-knowledge {cat} {path}" for path, cat in unindexed]
    head = (f"pre-push-harness-check: denied (skill-unindexed) \u2014 {len(unindexed)} file(s) inside "
            ".harness/skills/definitions/ are not registered in INDEX; push blocked.")
    nxt = "NEXT: run each RUN command below, then stage the new/updated files, commit, and retry the push."
    stop = "STOP: if integration fails, report the blocked push; do not push by another route."
    shown = list(cmds)
    while True:
        more = [f"DETAIL: (+{len(cmds) - len(shown)} more unregistered files not listed)"] if len(shown) < len(cmds) else []
        text = "\n".join([head, nxt, stop] + notes + [f"RUN: {c}" for c in shown] + more)
        if len(text.encode("utf-8")) <= 1300 or len(shown) <= 1:
            return text
        shown.pop()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--instruction-tests":
        for _ln in instruction_lines(sys.argv[2:]):
            print(_ln)
        sys.exit(0)
    main()
