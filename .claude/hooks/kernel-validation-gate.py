#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Kernel Validation Gate - PreToolUse Hook for TaskUpdate

Enforces: every SYCL kernel must have PyTorch validation.

Strategy:
- Triggers on any TaskUpdate setting status="completed"
- Determines which SYCL *.cpp files this branch actually changed (vs trunk).
  A file whose comment-stripped, whitespace-normalised text (a small C++ lexer)
  is equal in the old and new version is not a kernel change; added, deleted,
  binary, unreadable or doubtful files always are
  (HG-001: "if a kernel only changes comments then it is not a kernel change")
- Scans ONLY those changed files for FFI kernel functions
- Cross-checks pytorch_reference_test.rs for corresponding test functions
- If a kernel defined in a CHANGED file lacks a PyTorch test, blocks

Scope rationale (telemetry session 902f2934): the gate previously blocked EVERY
task completion on a branch that touched any kernel .cpp, and demanded that ALL
repo-wide unvalidated kernels have tests — including kernels the current task
never touched. That over-broad scope produced 28 spurious blocks + retry-thrash
against TaskUpdate. The gate now only requires validation for kernels whose
defining .cpp was changed on this branch.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, record_note
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR kernel-validation-gate helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)
try:
    from _hook_errors import tier_prefix, lead_line
except Exception:
    def tier_prefix(rid):
        return ""

    def lead_line(hook, verdict, rid, tier, what, limit=400):
        return "%s: %s (%s) — %s" % (hook, verdict, rid, what), None

NAME = "kernel-validation-gate"

# Paths relative to repo root
SYCL_DIR = "laiath/crates/laiath-kernels/sycl"
PYTORCH_TEST = "laiath/crates/laiath-kernels/tests/pytorch_reference_test.rs"

# Kernel crates the gate checks: (sycl dir, that crate's own reference test, export macro).
# A changed .cpp under a dir needs a row in that dir's own test file.
PAIRS = [
    (SYCL_DIR, PYTORCH_TEST, "LAIATH_API"),
    ("laiath/crates/laiath-multicard-kernels/sycl",
     "laiath/crates/laiath-multicard-kernels/tests/pytorch_reference_test.rs", "LAIATH_MC_API"),
]


def _ffi_pattern(macro: str):
    # FFI pattern: extern "C" <macro> int laiath_<name>(
    return re.compile(r'extern\s+"C"\s+' + re.escape(macro) + r'\s*\n?\s*int\s+(laiath_\w+)\s*\(')


FFI_PATTERN = _ffi_pattern("LAIATH_API")

# Known kernels that DON'T need PyTorch validation (infrastructure, not compute)
SKIP_KERNELS = {
    "laiath_gpu_init", "laiath_gpu_shutdown", "laiath_gpu_device_name",
    "laiath_gpu_global_mem_size", "laiath_gpu_sub_group_sizes",
    "laiath_gpu_malloc_device", "laiath_gpu_free",
    "laiath_gpu_memcpy_h2d", "laiath_gpu_memcpy_d2h",
}

# Source files that contain ONLY runtime/infrastructure FFIs — device/queue/
# memory lifecycle, device enumeration, telemetry — never numeric compute
# kernels. Every extern "C" symbol defined in these files is infra by
# construction, so demanding a PyTorch ground-truth test for it is a false
# positive (observed repeatedly: a one-line change to gpu_runtime.cpp blocked
# task completion on laiath_gpu_reset / _recycle_queue / _memcpy_d2d /
# _device_count / _enumerate_device / _fwd_marker, none of which have any
# numeric output to validate). Exempting the whole file — rather than chasing
# each new lifecycle FFI name in SKIP_KERNELS above — means adding another
# device/queue helper here can't reintroduce the false block. Compute kernels
# always live in their own per-kernel .cpp, never in the runtime file.
SKIP_FILES = {"gpu_runtime.cpp"}

# Multi-card crate: exports are `LAIATH_MC_API <ret> laiath_mc_*(` at line start, inside an
# `extern "C" {` block (mc_peer.cpp) or with a per-line `extern "C"` prefix; any return type.
MC_FFI_PATTERN = re.compile(
    r'^[ \t]*(?:extern\s+"C"\s+)?LAIATH_MC_API\s+[A-Za-z_][\w \t\*&]*?\b(laiath_mc_\w+)\s*\(', re.M)

# mc_mock.cpp holds stubs named like the mc_peer.cpp exports; scanning it would attribute a
# real export to the stub file.
MC_SKIP_FILES = {"mc_mock.cpp"}

# Peer-infrastructure exports of mc_peer.cpp: no numeric output to compare with PyTorch.
# Classes: context / event lifecycle (shared_ze_context, shared_destroy, ctx_create, ctx_bind,
# ctx_bound, ctx_destroy, events_init, events_pool_flags, events_release, events_reset),
# P2P copy and wait (push, wait_coll, drain, pending_copies, can_access_peer), byte copy and
# allocation (copy_d2d, rx_alloc, free), pointer lookup (ptr_device). The two-card tests of
# laiath-multicard-kernels/tests/mc_peer_two_card.rs cover them. laiath_mc_add_f32 is numeric
# and stays in scope.
MC_SKIP_KERNELS = {
    "laiath_mc_shared_ze_context", "laiath_mc_shared_destroy", "laiath_mc_ctx_create",
    "laiath_mc_ctx_bind", "laiath_mc_ctx_bound", "laiath_mc_ctx_destroy",
    "laiath_mc_pending_copies", "laiath_mc_can_access_peer", "laiath_mc_rx_alloc",
    "laiath_mc_free", "laiath_mc_events_init", "laiath_mc_events_pool_flags",
    "laiath_mc_push", "laiath_mc_wait_coll", "laiath_mc_drain", "laiath_mc_events_release",
    "laiath_mc_events_reset", "laiath_mc_copy_d2d", "laiath_mc_ptr_device",
}

# Per-pair scan rules keyed by sycl dir: (export pattern, skip files, skip kernels).
PAIR_RULES = {
    SYCL_DIR: (FFI_PATTERN, SKIP_FILES, SKIP_KERNELS),
    PAIRS[1][0]: (MC_FFI_PATTERN, MC_SKIP_FILES, MC_SKIP_KERNELS),
}


def _resolve_trunk_ref(repo_root: str) -> str:
    """Pick the most authoritative trunk reference for the merge-base diff.

    Prefer `origin/main` because local `main` often drifts behind the remote
    after a branch is cut from `origin/main` — in that case `main...HEAD`
    expands to a merge-base older than the real branch point and the diff
    falsely attributes trunk-side commits (incl. kernel changes) to HEAD.
    Fall back to local `main` when no `origin/main` exists (fresh clone
    without fetch, or non-standard remote name).
    """
    for ref in ("origin/main", "main"):
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--verify", "--quiet", ref],
                capture_output=True, text=True,
                cwd=repo_root, timeout=5,
            )
            if result.returncode == 0:
                return ref
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            continue
    return "main"


def _task_base_sha(repo_root: str) -> str | None:
    """Recorded validation base of the current task, or None (keep trunk diff).

    Loads .laiath/scripts/task_base.py by path (never `common`, whose
    __init__ rewraps stdout). Any failure, a legacy task, a stop or no task
    returns None so the caller keeps the `<trunk>...HEAD` diff.
    """
    try:
        import importlib.util
        from pathlib import Path

        repo = Path(repo_root)
        import _task_pointer
        rel = (_task_pointer.read_current_task(repo) or "").strip()
        if not rel:
            return None
        spec = importlib.util.spec_from_file_location(
            "task_base_by_path", str(repo / ".laiath" / "scripts" / "task_base.py"))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.resolve_base(repo, repo / rel)
        if res.sha and (res.source in ("flag", "env") or res.source.startswith("recorded:")):
            return res.sha
    except Exception:
        return None
    return None


_GIT_TIMEOUT = 10
_IDENT = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_RAW_PREFIXES = ("R", "LR", "uR", "UR", "u8R")
_INCLUDE_RE = re.compile(r"[ \t]*#[ \t]*include\b")


def _normalize_source(data: bytes | None) -> list[str] | None:
    """Comment-stripped, whitespace-normalised lines of a C++ source, or None on any doubt.

    Pure function. Phases follow C/C++: CRLF/CR -> LF, line splicing (a `\\` before
    a newline is removed, so a trailing `\\` on a `//` line extends the comment),
    then a lexer with CODE / LINE_COMMENT / BLOCK_COMMENT / STRING / CHAR states.
    Each comment becomes one space; whitespace runs collapse to one space; lines
    are stripped and empty lines dropped. Doubt (None): None input, NUL, invalid
    UTF-8, trigraph `??/`, trailing `\\` at EOF, raw string literal, unterminated
    block comment / string / char literal, a `#include <...>` header-name holding
    `//` or `/*`, or any lexer exception.

    Consequences: a changed trailing comment on a code line is comment-only (the
    code text is identical); a block comment that wraps or unwraps unchanged code
    changes the code lines (changed); `*p = 1;` lines are code; comment edits
    that shift `__LINE__` are not kernel changes (user rule, HG-001).
    """
    try:
        if data is None or b"\x00" in data:
            return None
        text = data.decode("utf-8")
        if text.startswith("\ufeff"):
            text = text[1:]
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if "??/" in text or text.endswith("\\"):
            return None
        text = text.replace("\\\n", "")
        for line in text.split("\n"):
            if _INCLUDE_RE.match(line) and "<" in line:
                seg = line.split("<", 1)[1].split(">", 1)[0]
                if "//" in seg or "/*" in seg:
                    return None
        out: list[str] = []
        n = len(text)
        i = 0
        in_num = False
        while i < n:
            c = text[i]
            nxt = text[i + 1] if i + 1 < n else ""
            if in_num:
                if c in _IDENT or c == ".":
                    out.append(c)
                    i += 1
                    continue
                if c in "+-" and text[i - 1] in "eEpP":
                    out.append(c)
                    i += 1
                    continue
                if c == "'" and nxt and nxt in _IDENT:
                    out.append(c)
                    i += 1
                    continue
                in_num = False
            if c == "/" and nxt == "/":
                j = text.find("\n", i + 2)
                i = n if j < 0 else j
                _space(out)
            elif c == "/" and nxt == "*":
                j = text.find("*/", i + 2)
                if j < 0:
                    return None
                i = j + 2
                _space(out)
            elif c == '"':
                k = i
                while k > 0 and text[k - 1] in _IDENT:
                    k -= 1
                if text[k:i] in _RAW_PREFIXES:
                    return None
                i = _quoted(text, i, '"', out)
                if i < 0:
                    return None
            elif c == "'":
                i = _quoted(text, i, "'", out)
                if i < 0:
                    return None
            elif c in " \t\v\f":
                _space(out)
                i += 1
            else:
                prev = text[i - 1] if i > 0 else ""
                if (c.isdigit() or (c == "." and nxt.isdigit())) and (not prev or prev not in _IDENT):
                    in_num = True
                out.append(c)
                i += 1
        lines = [ln.strip() for ln in "".join(out).split("\n")]
        return [ln for ln in lines if ln]
    except Exception:
        return None


def _space(out: list[str]) -> None:
    if not out or out[-1] != " ":
        out.append(" ")


def _quoted(text: str, i: int, quote: str, out: list[str]) -> int:
    """Copy a string/char literal starting at text[i]; return the index after it, or -1 on doubt."""
    out.append(quote)
    i += 1
    n = len(text)
    while i < n:
        c = text[i]
        if c == "\n":
            return -1
        if c == "\\":
            if i + 1 >= n:
                return -1
            out.append(c)
            out.append(text[i + 1])
            i += 2
            continue
        out.append(c)
        i += 1
        if c == quote:
            return i
    return -1


def _comment_only_change(old: bytes | None, new: bytes | None) -> bool:
    """True only when both versions normalise without doubt and the results are equal."""
    a = _normalize_source(old)
    if a is None:
        return False
    b = _normalize_source(new)
    return b is not None and a == b


def _blob(repo_root: str, spec: str) -> bytes | None:
    """Raw blob bytes of `git cat-file blob <spec>`; None on any failure."""
    try:
        r = subprocess.run(["git", "cat-file", "blob", spec], capture_output=True,
                           cwd=repo_root, timeout=_GIT_TIMEOUT)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return None
    return r.stdout if r.returncode == 0 else None


def _file_bytes(repo_root: str, rel: str) -> bytes | None:
    try:
        with open(os.path.join(repo_root, *rel.split("/")), "rb") as f:
            return f.read()
    except OSError:
        return None


def _name_status(repo_root: str, rev_args: list, pathspec: str) -> list | None:
    """[(status letter, repo path)] of .cpp files; None when git exits non-zero. Raises on timeout/OSError."""
    r = subprocess.run(
        ["git", "diff", "--name-status", "-z", "--no-renames", "--no-ext-diff",
         "--no-textconv", "--no-color", *rev_args, "--", pathspec],
        capture_output=True, cwd=repo_root, timeout=_GIT_TIMEOUT)
    if r.returncode != 0:
        return None
    toks = r.stdout.decode("utf-8", "replace").split("\0")
    if toks and toks[-1] == "":
        toks.pop()
    if len(toks) % 2:
        raise ValueError("odd name-status token count")
    return [(toks[k][:1], toks[k + 1]) for k in range(0, len(toks), 2) if toks[k + 1].endswith(".cpp")]


def _judge_source(repo_root: str, rev_args: list, pathspec: str, old_fn, new_fn) -> set | None:
    """Full repo paths changed in one source; None when its name-status exited non-zero."""
    entries = _name_status(repo_root, rev_args, pathspec)
    if entries is None:
        return None
    changed: set[str] = set()
    for st, path in entries:
        if st != "M" or not _comment_only_change(old_fn(path), new_fn(path)):
            changed.add(path)
    return changed


def _between(repo_root: str, old_rev: str, new_rev: str, pathspec: str) -> set | None:
    return _judge_source(repo_root, [old_rev, new_rev], pathspec,
                         lambda p: _blob(repo_root, f"{old_rev}:{p}"),
                         lambda p: _blob(repo_root, f"{new_rev}:{p}"))


def changed_paths_between(repo_root: str, old_rev: str, new_rev: str, pair=None) -> set[str] | None:
    """Full repo paths of kernel .cpp files (default pair) with a non-comment change between two commits.

    None when the name-status call fails.
    """
    try:
        return _between(repo_root, old_rev, new_rev, f"{(pair or PAIRS[0])[0]}/*.cpp")
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError, ValueError):
        return None


def get_changed_kernel_files(repo_root: str, pair=None) -> set[str] | None:
    """Return the set of *.cpp basenames under the pair's sycl dir (default SYCL_DIR) changed on this branch.

    Union of working-tree changes (vs HEAD), staged changes, and commits vs the
    task base or trunk. A file counts only when its comment-stripped,
    whitespace-normalised text differs between old and new (see
    `_normalize_source`), or it is added, deleted, type-changed, unreadable or
    doubtful: any error or doubt = changed. Verdicts are keyed by full repo path
    and never removed by a later source. Returns an empty set if nothing
    changed. Returns None if git is unavailable / errors — the caller treats
    None as "can't tell, fall back to the safe repo-wide default" (gate fires).
    """
    pathspec = f"{(pair or PAIRS[0])[0]}/*.cpp"
    base_sha = _task_base_sha(repo_root)
    head_old = lambda p: _blob(repo_root, f"HEAD:{p}")  # noqa: E731
    head_new = lambda p: _blob(repo_root, f"HEAD:{p}")  # noqa: E731
    code_paths: set[str] = set()
    saw_git = False
    try:
        sources = [
            lambda: _judge_source(repo_root, ["HEAD"], pathspec, head_old,
                                  lambda p: _file_bytes(repo_root, p)),
            lambda: _judge_source(repo_root, ["--cached"], pathspec, head_old,
                                  lambda p: _blob(repo_root, f":{p}")),
        ]
        if base_sha:
            sources.append(lambda: _between(repo_root, base_sha, "HEAD", pathspec))
        else:
            trunk = _resolve_trunk_ref(repo_root)
            mb: list = []

            def mb_old(p):
                if not mb:
                    try:
                        r = subprocess.run(["git", "merge-base", trunk, "HEAD"], capture_output=True,
                                           text=True, cwd=repo_root, timeout=_GIT_TIMEOUT)
                        mb.append(r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None)
                    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                        mb.append(None)
                return _blob(repo_root, f"{mb[0]}:{p}") if mb[0] else None

            sources.append(lambda: _judge_source(repo_root, [f"{trunk}...HEAD"], pathspec, mb_old, head_new))
        for run in sources:
            got = run()
            if got is None:
                continue
            saw_git = True
            code_paths |= got
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError, ValueError):
        return None  # git unavailable -> caller uses safe default
    if not saw_git:
        return None
    return {os.path.basename(p) for p in code_paths}


def has_kernel_changes(repo_root: str) -> bool:
    """Return True iff this branch touches any *.cpp under SYCL_DIR. None (git
    unavailable) is treated as True — safe default for kernel branches without
    git context."""
    for pair in PAIRS:
        changed = get_changed_kernel_files(repo_root, pair)
        if changed is None or changed:
            return True
    return False


def find_repo_root(start: str) -> str:
    """Walk up to find repo root (has laiath/ dir)."""
    # Normalize Windows paths
    p = os.path.normpath(os.path.abspath(start))
    for _ in range(20):  # safety limit
        if os.path.isdir(os.path.join(p, "laiath")):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return os.path.normpath(os.path.abspath(start))


def get_all_kernels(repo_root: str, pair=None) -> dict[str, str]:
    """Scan SYCL source files for all exported kernel functions.

    Returns {kernel_name: source_cpp_basename} so the caller can scope the gate
    to kernels defined in files actually changed on the branch.
    """
    pair = pair or PAIRS[0]
    sycl_dir = os.path.join(repo_root, pair[0])
    pattern, skip_files, skip_kernels = PAIR_RULES[pair[0]]
    kernels: dict[str, str] = {}
    if not os.path.isdir(sycl_dir):
        return kernels
    for fname in os.listdir(sycl_dir):
        if not fname.endswith(".cpp"):
            continue
        if fname in skip_files:
            continue  # pure runtime/infra file — no compute kernels to validate
        fpath = os.path.join(sycl_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
            for m in pattern.finditer(content):
                name = m.group(1)
                if name not in skip_kernels:
                    kernels[name] = fname
        except Exception:
            pass
    return kernels


def test_file_exists(repo_root: str, pair) -> bool:
    return os.path.exists(os.path.join(repo_root, pair[1]))


def get_validated_kernels(repo_root: str, pair=None) -> set[str]:
    """Scan pytorch_reference_test.rs for kernel names mentioned in test functions."""
    test_path = os.path.join(repo_root, (pair or PAIRS[0])[1])
    validated = set()
    if not os.path.exists(test_path):
        return validated
    try:
        with open(test_path, "r", encoding="utf-8") as f:
            content = f.read()
        # Match kernel names in any context: function calls, fn pointers, references
        for m in re.finditer(r'(laiath_\w+)', content):
            validated.add(m.group(1))
    except Exception:
        pass
    return validated


def main():
    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        input_data = json.loads(_raw)
        try:
            import _task_pointer as _tpp
            _tpp.set_payload(input_data)
        except Exception:
            pass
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
    if input_data.get("hook_event_name") != "PreToolUse":
        sys.exit(0)
    if input_data.get("tool_name") != "TaskUpdate":
        sys.exit(0)

    tool_input = input_data.get("tool_input", {})
    if tool_input.get("status") != "completed":
        sys.exit(0)

    # Allow if task description contains escape marker
    desc = tool_input.get("description", "")
    if "PENDING_PYTORCH_VALIDATION" in desc:
        sys.exit(0)

    # Find repo root
    cwd = input_data.get("cwd", os.getcwd())
    repo_root = find_repo_root(cwd)

    # Scope: only fire when the current branch actually touches kernel sources.
    # Docs-only / harness-only / refactor branches must not be blocked.
    # Each pair (sycl dir, its own test file, export macro) is checked on its own:
    # a changed .cpp needs a row in that dir's test file, never in another pair's.
    unvalidated = []
    tests = []
    n_all = n_scope = n_valid = 0
    for pair in PAIRS:
        changed_files = get_changed_kernel_files(repo_root, pair)
        if changed_files is not None and not changed_files:
            continue
        skip_files = PAIR_RULES[pair[0]][1]
        if changed_files is not None:
            changed_files = {f for f in changed_files if f not in skip_files}
            if not changed_files:
                continue
        if not test_file_exists(repo_root, pair):
            # changed .cpp with no test file at all: block, naming the missing file
            unvalidated.append(f"<missing test file for {pair[0]}>")
            tests.append(pair[1])
            continue
        all_kernels = get_all_kernels(repo_root, pair)
        validated = get_validated_kernels(repo_root, pair)
        # changed_files is None only when git is unavailable: safe repo-wide default.
        if changed_files is None:
            in_scope = list(all_kernels.keys())
        else:
            in_scope = [k for k, src in all_kernels.items() if src in changed_files]
        missing = [k for k in in_scope if k not in validated]
        n_all += len(all_kernels)
        n_scope += len(in_scope)
        n_valid += len(validated)
        if missing:
            unvalidated += missing
            tests.append(pair[1])

    record_note(NAME, "scope", f"repo_root={repo_root} all={n_all} in_scope={n_scope} validated={n_valid} unvalidated={len(unvalidated)}", input_data.get("session_id"))
    if not unvalidated:
        # Every changed-file kernel is validated, allow
        sys.exit(0)

    # Block with list of unvalidated kernels
    user_notice = ("[TASK BLOCKED] Changed SYCL kernels lack PyTorch reference tests, so the task was not marked.")
    agent_recovery = build_deny_text(unvalidated, tests)
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": repeat_form(NAME, input_data, agent_recovery),
        },
    }
    record_deny(NAME, "deny", input_data, user_notice)
    print(json.dumps(output, ensure_ascii=False))
    sys.exit(0)


def build_deny_text(unvalidated: list, tests: list | None = None) -> str:
    """Deny text in the hook message contract (verdict, NEXT, STOP, DETAIL); the kernel list is trimmed to fit 1300 bytes."""
    where = ", ".join(tests or [PYTORCH_TEST])
    head, over = lead_line(NAME, "denied", "kernel-unvalidated", tier_prefix("RC28"),
                           f"{len(unvalidated)} changed SYCL kernel(s) lack a PyTorch ground-truth test in {where}.")
    nxt = ("NEXT: add a test in pytorch_reference_test.rs for every SYCL kernel .cpp changed on the branch "
           "(export PyTorch reference data, run the tests until they pass), then retry.")
    stop = ("STOP: A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked; "
            "mark the task description 'PENDING_PYTORCH_VALIDATION' only when the user approved proceeding without validation.")
    lead = [head, nxt, stop] + ([f"DETAIL: {over}"] if over else [])
    shown = list(unvalidated)
    while True:
        more = [f"DETAIL: (+{len(unvalidated) - len(shown)} more kernels not listed)"] if len(shown) < len(unvalidated) else []
        text = "\n".join(lead + [f"DETAIL: kernel {k}" for k in shown] + more)
        if len(text.encode("utf-8")) <= 1300 or len(shown) <= 1:
            return text
        shown.pop()


if __name__ == "__main__":
    main()
