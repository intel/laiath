#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Static regression guard: a write under `/tmp`, `/var/tmp` or `/dev/shm` must not return.

Rule: `.claude/rules/environment-and-shell.md` bullet "Temp & scratch (canonical rule; all OS)". Six scans, all AST or line based, stdlib only:
  1  non-test code (`.claude/hooks`, `.laiath/scripts`): a string constant that starts with a scratch root, a `tempfile` call with no `dir=`, any `tempfile.gettempdir()`
  2  test code (`.claude/hooks/tests`, `.laiath/scripts/tests`): a writer call whose argument tree holds a scratch-root literal; 2b: a test that sets its own TMPDIR/TEMP/TMP to one
  3  instruction text: a write verb followed on the same line by a scratch root
  4  non-test code: an outside-repo cache writer or locator (`Path.home()`, `expanduser(`, a `.cache` or `XDG_*` string, `$HOME/.cache`)
  5  agent instruction text: a fixed `.laiath/tmp/<name>.(log|sh|json)` outside `s/`, `t/`, `run/`, `worktrees/` (two sessions would overwrite it)
  6  non-Python code: a `/tmp`-like path, `mktemp` without `-p`/`--tmpdir=`, `%TEMP%`, `%TMP%`, `temp_dir()`, `$HOME/.cache` or `~/.cache` in `.sh .bat .cmd .ps1`
     (under `NONTEST_DIRS`, `tools/`, `workloads/`) and in `laiath/crates/*/src/**/*.rs`; a comment line is skipped; a `.rs` file is scanned only up to its first
     `#[cfg(test)]` or `#[cfg(all(test` line (limit: code after that line, test modules and anything following them in the same file, is not scanned); a path with `/tests/` is skipped
Every hit must be a fix or an ALLOWLIST entry (`<file>::<snippet>` -> reason with an allowed prefix); a real write is never allowlisted, and an entry that matches nothing fails.
Scanner functions take source text so the controls feed synthetic snippets.

Run with:
    python3 .claude/hooks/tests/core_gates/test_tmp_location_lint.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_tmp_location_lint.py

No external dependencies -- stdlib only.
"""
# HOOK-CHANGE-TRIAGE 2026-11-28: new lint test_tmp_location_lint.py, no hook or older assertion changed;
# failure was "none (new coverage)"; verdict: ADDED;
# evidence: the unified temp root design; action: test added.
from __future__ import annotations

import ast
import functools
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT  # noqa: E402

SCRATCH_ROOTS_LIT = ("/tmp", "/var/tmp", "/dev/shm")
TEMPFILE_FUNCS = frozenset({"mkdtemp", "mkstemp", "NamedTemporaryFile", "TemporaryDirectory", "TemporaryFile",
                            "SpooledTemporaryFile", "mktemp"})
TMPDIR_KEYS = frozenset({"TMPDIR", "TEMP", "TMP"})
# `no-helper:` is the one prefix added to the brief's list: a script that honours TMPDIR but cannot import `laiath_tmp`.
ALLOWED_PREFIXES = ("data:", "remote:", "model-enable:", "read-only:", "test-only:", "bootstrap:", "own-tmpdir:", "no-helper:", "cache:", "sanctioned:", "product:")

NONTEST_DIRS = (".claude/hooks", ".laiath/scripts", "skills", "tools")
VENDORED = ("skills/profiling/vtune-lite/",)          # third-party tree, never edited here
TEST_DIRS = (".claude/hooks/tests", ".laiath/scripts/tests")
FIXED_NAME_ENTRIES = (".claude/agents", ".claude/commands", ".claude/rules", "CLAUDE.md", "AGENTS.md", ".laiath/workflow.md")
TEXT_ENTRIES = (".claude/agents", ".claude/commands", ".claude/rules", "CLAUDE.md", "AGENTS.md", ".laiath/workflow.md",
                "docs/setup", ".claude/hooks/tests/WRITING_TESTS.md", ".claude/hooks/AGENTS.md", "skills", "tools")

# <repo-relative file>::<snippet> -> reason (prefix from ALLOWED_PREFIXES). Snippet: the constant's first 60 chars (newlines as spaces),
# the unparsed call (first 60 chars), or the stripped text line (first 60 chars). Never a line number.
_PYTEST_LOG = "test-only: the PYTEST_CURRENT_TEST branch puts a hook log under the process temp dir (the runner sets TMPDIR to .laiath/tmp/run), never a live path"
ALLOWLIST: dict[str, str] = {
    ".claude/hooks/_hook_errors.py::tempfile.gettempdir()": _PYTEST_LOG,
    ".claude/hooks/hook-compile-check.py::tempfile.gettempdir()": _PYTEST_LOG,
    ".claude/hooks/plan-write-gate.py::tempfile.gettempdir()": _PYTEST_LOG,
    ".claude/hooks/protected-path-gate.py::tempfile.gettempdir()": _PYTEST_LOG,
    ".claude/hooks/session-start.py::tempfile.gettempdir()":
        "read-only: the cwd of a 4 s preflight probe subprocess, nothing is created there",
    ".claude/hooks/_run_registry.py::/tmp/claude-%d/*/*/tasks/*.output":
        "read-only: TASK_OUT_GLOB globs the CLI's own task output files to read them; nothing is written there",
    ".claude/hooks/_run_registry.py::/tmp/claude-*/*/*/tasks/*.output":
        "read-only: TASK_OUT_GLOB globs the CLI's own task output files to read them; nothing is written there",
    ".laiath/scripts/exec_target.py::/tmp/laiath-verify":
        "remote: scratch dir on the ssh target box, not on this host",
    ".laiath/scripts/exec_target.py::/tmp/laiath-verify/exec_target_":
        "remote: scratch file prefix on the ssh target box, not on this host",
    ".laiath/scripts/remote_test.py::/tmp/remote-test-":
        "remote: the work dir on the remote box that the composed ssh steps create, not on this host",
    ".laiath/scripts/remote_test.py::/tmp/laiath-remote-test-ship.lock":
        "remote: flock file inside the target container (`docker exec <c> flock <path>`), never created on this host",
    ".laiath/scripts/perf_vs_base.py::tempfile.mkdtemp(prefix='laiath-perf-ready-')":
        "no-helper: the file is base64-inlined into an at-base `python -c exec(...)` where laiath_tmp cannot be imported; the default location follows TMPDIR",
    ".laiath/scripts/perf_vs_base.py::tempfile.TemporaryDirectory(prefix='perf_vs_base_')":
        "no-helper: the file is base64-inlined into an at-base `python -c exec(...)` where laiath_tmp cannot be imported; the default location follows TMPDIR",
    ".laiath/scripts/regress_parity.py::tempfile.mkstemp(prefix='regress-parity-server-', suffix='.l":
        "no-helper: an exact AST import allowlist test pins this file's imports so laiath_tmp cannot be imported; the default location follows TMPDIR",
    "skills/debug/live_capture/proc_snapshot.py::tempfile.gettempdir()":
        "no-helper: fallback only for a copy of the skill outside a checkout (no .laiath dir to hold the run root); inside a checkout the pid dir is .laiath/tmp/run",
    "skills/governance/harness-monitor/scripts/collect.py::tempfile.gettempdir()":
        "no-helper: fallback only for a copy of the skill outside a checkout (no .laiath dir to hold the scratch root); inside a checkout it is .laiath/tmp/harness-monitor",
    "skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/kernel_specific_skills/infllmv2-sparse-attention/vllm-integration/assets/infllmv2_esimd_attn.py::/tmp/sparse_kv_dump.pt":
        "remote: payload asset patched into vLLM on the remote B70 box, never run on this host",
    "skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/kernel_specific_skills/moe-kernels/vllm-integration/assets/minicpm5_moe.py::/tmp/minicpm5_profile.jsonl":
        "remote: payload asset patched into vLLM on the remote B70 box, never run on this host",
    'skills/kernel/references/vllm_mtp_debug_patchers.md::4. **One-shot idempotent patch script:** Keep remote vLLM ed':
        "remote: instruction text for a command that runs on the remote/target box over ssh or docker exec, not on this host",
    'skills/kernel/vllm_mtp_debug.md::scp -P 2222 patch_mtp_dump.py root@<ip>:/tmp/':
        "remote: instruction text for a command that runs on the remote/target box over ssh or docker exec, not on this host",
    "skills/kernel/vllm_mtp_debug.md::ssh -p <port> root@<ip> 'cd /tmp && python3 patch_mtp_dump.p":
        "remote: instruction text for a command that runs on the remote/target box over ssh or docker exec, not on this host",
    "skills/kernel/vllm_mtp_debug.md::ssh -p <port> root@<ip> 'source /opt/miniforge3/etc/profile.":
        "remote: instruction text for a command that runs on the remote/target box over ssh or docker exec, not on this host",
    "skills/kernel/vllm_mtp_debug.md::ssh -p <port> root@<ip> 'grep \"startup complete\" /tmp/vllm.l":
        "remote: instruction text for a command that runs on the remote/target box over ssh or docker exec, not on this host",
    'skills/pipeline/remote-build-test.md::`docker exec -i <name> flock /tmp/laiath-remote-test-ship.lo':
        "remote: instruction text for a command that runs on the remote/target box over ssh or docker exec, not on this host",
    'skills/tooling/references/sglang-xpu-gguf-deploy-troubleshooting.md::(Reuses existing vocab IDs without changing `len(tokenizer)`':
        "remote: instruction text for a command that runs on the remote/target box over ssh or docker exec, not on this host",
    'skills/tooling/sglang-xpu-gguf-deploy.md::bash scripts/start_qwen3_6_service.sh > /tmp/sglang_server.l':
        "remote: instruction text for a command that runs on the remote/target box over ssh or docker exec, not on this host",
    # HOOK-CHANGE-TRIAGE 2026-12-24 stale allowlist entry removed: the rule text no longer mentions /tmp in its "Never export the whole repo" line, so the entry matched nothing;
    # failure was "allowlist entries that match nothing (remove them)"; verdict: TEST-WRONG; evidence: .claude/rules/environment-and-shell.md line 36; action: entry removed.
    # scan 4: outside-repo cache writers and locators (`cache:` = not yet moved or legacy-only, see docs/harness/tmp-cache-layout.md)
    '.claude/hooks/_claim_integrity.py::os.path.expanduser(target)':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.claude/hooks/_claim_integrity.py::os.path.expanduser(d)':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.claude/hooks/_claim_ledger.py::os.path.expanduser(p)':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    ".claude/hooks/_option_pipeline.py::os.path.expanduser('~/.gemini/antigravity-cli/brain')":
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.claude/hooks/plain-pytest-gate.py::os.path.expanduser(seg[1])':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    ".claude/hooks/protected-path-gate.py::os.path.expanduser('~')":
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.claude/hooks/protected-path-gate.py::.cache':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    ".claude/hooks/session-start.py::os.path.expanduser('~')":
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.claude/hooks/session-start.py::.cache':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.claude/hooks/session-start.py::Path.home()':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.laiath/scripts/child_env.py::Path.home()':
        "cache: child process env: XDG_* are pointed at the scratch dir (`scratch/xdg/...`) so a child never writes the user's real cache; Path.home() is read for the real-home view only",
    '.laiath/scripts/child_env.py::XDG_CONFIG_HOME':
        "cache: child process env: XDG_* are pointed at the scratch dir (`scratch/xdg/...`) so a child never writes the user's real cache; Path.home() is read for the real-home view only",
    '.laiath/scripts/child_env.py::XDG_DATA_HOME':
        "cache: child process env: XDG_* are pointed at the scratch dir (`scratch/xdg/...`) so a child never writes the user's real cache; Path.home() is read for the real-home view only",
    '.laiath/scripts/child_env.py::XDG_STATE_HOME':
        "cache: child process env: XDG_* are pointed at the scratch dir (`scratch/xdg/...`) so a child never writes the user's real cache; Path.home() is read for the real-home view only",
    '.laiath/scripts/child_env.py::XDG_CACHE_HOME':
        "cache: child process env: XDG_* are pointed at the scratch dir (`scratch/xdg/...`) so a child never writes the user's real cache; Path.home() is read for the real-home view only",
    ".laiath/scripts/claim_funnel.py::os.path.expanduser('~')":
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.laiath/scripts/epic.py::Path.home()':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.laiath/scripts/epic.py::Path(m.group(1)).expanduser()':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    '.laiath/scripts/model_source.py::Path.home()':
        'sanctioned: user-chosen bulk model-weights dir outside the checkout (multi-GB, shared across checkouts); the `LAIATH_MODEL_DIR`-style override exists and the path is documented',
    '.laiath/scripts/ref_repos.py::.cache':
        'cache: legacy fallback only: names the old `~/.cache/laiath/refs` so `laiath_tmp.cache_dir` can read it; the new default is `.laiath/cache/refs`, nothing is written there',
    ".laiath/scripts/ref_repos.py::os.path.expanduser('~')":
        'cache: legacy fallback only: names the old `~/.cache/laiath/refs` so `laiath_tmp.cache_dir` can read it; the new default is `.laiath/cache/refs`, nothing is written there',
    '.laiath/scripts/remote_job.py::"${LAIATH_REMOTE_JOB_ROOT:-$HOME/.cache/laiath-jobs}"':
        'remote: path on the ssh target box (`$HOME` there), not on this host',
    '.laiath/scripts/remote_test.py::$HOME/.cache/laiath-remote-cmd':
        'remote: path on the ssh target box (`$HOME` there), not on this host',
    "skills/debug/live_capture/autoinstall.py::os.path.expanduser('~\\\\AppData\\\\Local')":
        'cache: legacy fallback only: names the old per-user `laiath-dbgtools` dir so `laiath_tmp.cache_dir` can read it; the new default is `.laiath/cache/dbgtools`, nothing is written there',
    'skills/debug/live_capture/autoinstall.py::.cache':
        'cache: legacy fallback only: names the old per-user `laiath-dbgtools` dir so `laiath_tmp.cache_dir` can read it; the new default is `.laiath/cache/dbgtools`, nothing is written there',
    'skills/debug/live_capture/autoinstall.py::XDG_CACHE_HOME':
        'cache: legacy fallback only: names the old per-user `laiath-dbgtools` dir so `laiath_tmp.cache_dir` can read it; the new default is `.laiath/cache/dbgtools`, nothing is written there',
    "skills/debug/live_capture/autoinstall.py::os.path.expanduser('~')":
        'cache: legacy fallback only: names the old per-user `laiath-dbgtools` dir so `laiath_tmp.cache_dir` can read it; the new default is `.laiath/cache/dbgtools`, nothing is written there',
    "skills/debug/live_capture/install_tools_windows.py::os.path.expanduser('~\\\\AppData\\\\Local')":
        'sanctioned: user-requested debugger tool install into the per-user tool dir (`%LOCALAPPDATA%`), not a cache or scratch write; the tools must outlive any checkout',
    'skills/governance/harness-monitor/scripts/collect.py::Path(m.group(1)).expanduser()':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    'skills/governance/harness-monitor/scripts/local_monitor.py::Path.home()':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    'skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/kernel_basic_skills/hw-profile-and-asm-analysis/assets/isa-gates/check_wait_load_isa.py::\\s*(%[\\w.]+) = load .*?!lsc.cache.ctrl !(\\d+)':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    "skills/optimization/kernel_optimizer/tools/moe_qwen35_probe/moe_qwen35_common.py::os.path.expanduser('~/llm-scaler/vllm/custom-esimd-kernels-v":
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    'skills/optimization/kernel_optimizer/workflow/pilot_cases/gemm_q4k_bf16_ptl/validate_definition.py::~/.cache/flashinfer_bench/dataset/definitions/gemm/gemm_q4k_':
        'read-only: path normalisation or a probe/read of an existing location, nothing is created there (`.cache` / `~` here is matched or read, not written)',
    # scan 6: shell, batch, PowerShell and Rust writers
    'tools/setup/bootstrap_env.sh::SCRATCH="${LAIATH_SCRATCH_DIR:-${HOME}/.cache/laiath-setup}"':
        'bootstrap: the headless environment bootstrap runs before a checkout `.venv` exists; `LAIATH_SCRATCH_DIR` overrides the default `~/.cache/laiath-setup`',
}


# ---- helpers ---------------------------------------------------------------------------------------------------------

def _is_scratch_literal(s: str) -> bool:
    return s.startswith(SCRATCH_ROOTS_LIT)


def _snip(s: str) -> str:
    return s.replace("\n", " ")[:60]


@functools.lru_cache(maxsize=4)
def _parse(src: str):
    try:
        return ast.parse(src)
    except SyntaxError:
        return None


@functools.lru_cache(maxsize=4)
def _nodes(tree) -> tuple:
    return tuple(ast.walk(tree))


def _docstring_ids(tree) -> set[int]:
    """ids of string Constant nodes that stand as a bare expression statement (docstrings and string notes)."""
    return {id(n.value) for n in _nodes(tree)
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)}


def _tempfile_names(tree):
    """-> (module aliases of tempfile, {local name: tempfile function name})."""
    mods, funcs = {"tempfile"}, {}          # the bare name counts even when the import is not visible
    for n in _nodes(tree):
        if isinstance(n, ast.Import):
            mods.update(a.asname or a.name for a in n.names if a.name == "tempfile")
        elif isinstance(n, ast.ImportFrom) and n.module == "tempfile":
            funcs.update({(a.asname or a.name): a.name for a in n.names})
    return mods, funcs


def _tempfile_call_name(call: ast.Call, mods, funcs):
    f = call.func
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in mods:
        return f.attr
    if isinstance(f, ast.Name) and f.id in funcs:
        return funcs[f.id]
    return None


def _has_dir_kw(call: ast.Call) -> bool:
    for k in call.keywords:
        if k.arg == "dir" and not (isinstance(k.value, ast.Constant) and k.value.value is None):
            return True
    return False


# ---- scan 1: non-test code -------------------------------------------------------------------------------------------

def scan_nontest(src: str):
    """-> [(snippet, lineno, kind)] for scan 1."""
    tree = _parse(src)
    if tree is None:
        return []
    doc = _docstring_ids(tree)
    mods, funcs = _tempfile_names(tree)
    skip: set[int] = set()
    out = []
    for n in _nodes(tree):
        if isinstance(n, ast.JoinedStr):
            skip.update(id(v) for v in n.values)
            v0 = n.values[0] if n.values else None
            if isinstance(v0, ast.Constant) and isinstance(v0.value, str) and _is_scratch_literal(v0.value) and id(n) not in doc:
                out.append((_snip(v0.value), n.lineno, "literal"))
    for n in _nodes(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc and id(n) not in skip:
            if _is_scratch_literal(n.value):
                out.append((_snip(n.value), n.lineno, "literal"))
        elif isinstance(n, ast.Call):
            name = _tempfile_call_name(n, mods, funcs)
            if name == "gettempdir":
                out.append((_snip(ast.unparse(n)), n.lineno, "gettempdir"))
            elif name in TEMPFILE_FUNCS and not _has_dir_kw(n):
                out.append((_snip(ast.unparse(n)), n.lineno, "tempfile-no-dir"))
    return sorted(set(out), key=lambda t: (t[1], t[0]))


# ---- scan 2 and 2b: test code ----------------------------------------------------------------------------------------

def _contains_scratch(node, scratch_names: frozenset = frozenset()) -> bool:
    for x in ast.walk(node):
        if isinstance(x, ast.Constant) and isinstance(x.value, str) and _is_scratch_literal(x.value):
            return True
        if isinstance(x, ast.Name) and x.id in scratch_names:
            return True
    return False


def _open_writes(call: ast.Call) -> bool:
    f = call.func
    is_open = (isinstance(f, ast.Name) and f.id == "open") or (isinstance(f, ast.Attribute) and f.attr == "open")
    if not is_open:
        return False
    modes = [a for a in call.args[1:2] if isinstance(a, ast.Constant)] + [k.value for k in call.keywords
                                                                            if k.arg == "mode" and isinstance(k.value, ast.Constant)]
    if isinstance(f, ast.Attribute):          # Path.open(mode) and io.open(path, mode)
        modes += [a for a in call.args[:1] if isinstance(a, ast.Constant)]
    return any(isinstance(m.value, str) and set(m.value) & set("wax+") and set(m.value) <= set("rwxabt+U") for m in modes)


def scan_test_writers(src: str):
    """-> [(snippet, lineno, kind)] for scan 2: a writer call with a scratch-root literal in its argument tree."""
    if "/tmp" not in src and "/dev/shm" not in src:        # no scratch-root literal anywhere: nothing to flag (speed)
        return []
    tree = _parse(src)
    if tree is None:
        return []
    mods, funcs = _tempfile_names(tree)
    names = frozenset(t.id for n in _nodes(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                      and isinstance(n.value.value, str) and _is_scratch_literal(n.value.value)
                      for t in n.targets if isinstance(t, ast.Name))
    out = []
    for n in _nodes(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        attr = f.attr if isinstance(f, ast.Attribute) else None
        base = f.value.id if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else None
        if attr in ("write_text", "write_bytes"):
            hit = _contains_scratch(f, names)          # the receiver is the path; the argument is the data written
        else:
            writer = (_open_writes(n) or attr in ("mkdir", "touch", "makedirs")
                      or (base == "shutil" and (attr.startswith("copy") or attr in ("move", "rmtree")))
                      or (_tempfile_call_name(n, mods, funcs) in TEMPFILE_FUNCS and _has_dir_kw(n)))
            hit = writer and _contains_scratch(n, names)
        if hit:
            out.append((_snip(ast.unparse(n)), n.lineno, "writer"))
    return sorted(set(out), key=lambda t: (t[1], t[0]))


def _value_is_scratch(node, mods, funcs) -> bool:
    for x in ast.walk(node):
        if isinstance(x, ast.Constant) and isinstance(x.value, str) and _is_scratch_literal(x.value):
            return True
        if isinstance(x, ast.Call) and _tempfile_call_name(x, mods, funcs) == "gettempdir":
            return True
    return False


def scan_test_tmpdir(src: str):
    """-> [(snippet, lineno, kind)] for scan 2b: a test that sets TMPDIR/TEMP/TMP to a scratch-root literal or gettempdir()."""
    if not any(x in src for x in ("/tmp", "/dev/shm", "gettempdir")):        # nothing a TMPDIR value could be flagged for (speed)
        return []
    tree = _parse(src)
    if tree is None:
        return []
    mods, funcs = _tempfile_names(tree)
    out = []

    def key_of(node):
        return node.value if isinstance(node, ast.Constant) and node.value in TMPDIR_KEYS else None

    for n in _nodes(tree):
        pairs = []
        if isinstance(n, ast.Assign):
            pairs += [(key_of(t.slice), n.value) for t in n.targets if isinstance(t, ast.Subscript)]
        elif isinstance(n, ast.Dict):
            pairs += [(key_of(k), v) for k, v in zip(n.keys, n.values) if k is not None]
        elif isinstance(n, ast.Call):
            pairs += [(k.arg if k.arg in TMPDIR_KEYS else None, k.value) for k in n.keywords]
            if isinstance(n.func, ast.Attribute) and n.func.attr in ("setenv", "setdefault", "putenv") and len(n.args) >= 2:
                pairs.append((key_of(n.args[0]), n.args[1]))
        for k, v in pairs:
            if k and _value_is_scratch(v, mods, funcs):
                out.append((_snip(ast.unparse(v)), n.lineno, "tmpdir"))
    return sorted(set(out), key=lambda t: (t[1], t[0]))


# ---- scan 3: instruction text ----------------------------------------------------------------------------------------

_VERB = r"(?:(?<![-=<>|])>>?|\btee\b|\s-o\s|\s-C\s|\bcp\b|\bmv\b|\bmktemp\b|worktree add|git archive)"
_TARGET = r"(?<![\w.~$\-])(?:/tmp|/var/tmp|/dev/shm)(?![\w\-])"
_TEXT_RE = re.compile(_VERB + r".*" + _TARGET)


def scan_text(text: str):
    """-> [(snippet, lineno, kind)] for scan 3: a write verb, then on the same line a scratch root."""
    return [(_snip(ln.strip()), i, "text") for i, ln in enumerate(text.splitlines(), 1) if _TEXT_RE.search(ln)]


# ---- scan 4: outside-repo cache writers -----------------------------------------------------------------------------

_CACHE_STR_RE = re.compile(r"\.cache\b|XDG_[A-Z_]+|\$HOME/\.cache|~/\.cache")


def scan_cache(src: str):
    """-> [(snippet, lineno, kind)] for scan 4: `Path.home()`, `expanduser(`, or a string naming `.cache`/`XDG_*`/`$HOME/.cache`."""
    if not any(x in src for x in ("home()", "expanduser", ".cache", "XDG_")):        # nothing to flag (speed)
        return []
    tree = _parse(src)
    if tree is None:
        return []
    doc = _docstring_ids(tree)
    skip: set[int] = set()
    out = []
    for n in _nodes(tree):
        if isinstance(n, ast.JoinedStr):
            skip.update(id(v) for v in n.values)
            for v in n.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str) and _CACHE_STR_RE.search(v.value) and id(n) not in doc:
                    out.append((_snip(v.value), n.lineno, "cache-literal"))
    for n in _nodes(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("home", "expanduser"):
            out.append((_snip(ast.unparse(n)), n.lineno, "cache-home"))
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc and id(n) not in skip \
                and _CACHE_STR_RE.search(n.value):
            out.append((_snip(n.value), n.lineno, "cache-literal"))
    return sorted(set(out), key=lambda t: (t[1], t[0]))


# ---- scan 5: fixed shared names in instruction text ------------------------------------------------------------------

_FIXED_NAME_RE = re.compile(r"\.laiath/tmp/(?!(?:s|t|run|worktrees|shared)/)[A-Za-z0-9_.-]+\.(?:log|sh|json)\b")


def scan_fixed_names(text: str):
    """-> [(snippet, lineno, kind)] for scan 5: a fixed `.laiath/tmp/<name>.(log|sh|json)` that every session would share."""
    return [(_snip(ln.strip()), i, "fixed-name") for i, ln in enumerate(text.splitlines(), 1) if _FIXED_NAME_RE.search(ln)]


# ---- scan 6: shell, batch, PowerShell and Rust writers -------------------------------------------------------------

_NONPY_TARGET_RE = re.compile(r"(?<![\w.~$\-])(?:/tmp|/var/tmp|/dev/shm)(?![\w\-])")
_NONPY_OTHER_RE = re.compile(r"%TEMP%|%TMP%|\btemp_dir\(\)|\$\{?HOME\}?/\.cache|~/\.cache", re.IGNORECASE)
_MKTEMP_RE = re.compile(r"\bmktemp\b")
_MKTEMP_SAFE_RE = re.compile(r"\s-[A-Za-z]*p\b|--tmpdir=")
_COMMENT_STARTS = ("#", "//", "rem ", "::")


def scan_nonpy(src: str, rust: bool = False):
    """-> [(snippet, lineno, kind)] for scan 6. A `.rs` source stops at its first `#[cfg(test)]` or `#[cfg(all(test` line (code after it is not scanned)."""
    out = []
    for i, ln in enumerate(src.splitlines(), 1):
        st = ln.strip()
        if rust and st.startswith(("#[cfg(test)]", "#[cfg(all(test")):
            break
        if st.lower().startswith(_COMMENT_STARTS):
            continue
        hit = bool(_NONPY_TARGET_RE.search(ln) or _NONPY_OTHER_RE.search(ln))
        if not hit and _MKTEMP_RE.search(ln) and not _MKTEMP_SAFE_RE.search(ln):
            hit = True
        if hit:
            out.append((_snip(st), i, "nonpy"))
    return out


# ---- tree walk -------------------------------------------------------------------------------------------------------

def _read(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _walk(rel_dir: str, suffix: str):
    root = os.path.join(REPO_ROOT, rel_dir)
    for dp, dns, fns in os.walk(root):
        # .runs / .ult_cache / .tmp: gitignored run output (kernel_optimizer runs, the checkout temp root), not code
        dns[:] = sorted(d for d in dns if d not in ("__pycache__", ".git", "node_modules", ".runs", ".ult_cache", ".tmp"))
        for fn in sorted(fns):
            if fn.endswith(suffix):
                yield os.path.relpath(os.path.join(dp, fn), REPO_ROOT).replace(os.sep, "/")


def _is_test_path(rel: str) -> bool:
    return any(rel.startswith(t + "/") for t in TEST_DIRS) or ("/tests/" in "/" + rel and rel.startswith(("skills/", "tools/")))


def _is_vendored(rel: str) -> bool:
    return rel.startswith(VENDORED)


@functools.lru_cache(maxsize=1)
def all_hits():
    """{scan name: [(file, snippet, lineno, kind)]} for the live tree."""
    res = {"scan1": [], "scan2": [], "scan2b": [], "scan3": [], "scan4": [], "scan5": [], "scan6": []}
    for d in NONTEST_DIRS + ("workloads",):
        for suf in (".sh", ".bat", ".cmd", ".ps1"):
            for rel in _walk(d, suf):
                if _is_test_path(rel) or _is_vendored(rel):
                    continue
                res["scan6"] += [(rel,) + h for h in scan_nonpy(_read(os.path.join(REPO_ROOT, rel)))]
    crates = os.path.join(REPO_ROOT, "laiath", "crates")
    if os.path.isdir(crates):
        for c in sorted(os.listdir(crates)):
            for rel in _walk("laiath/crates/{}/src".format(c), ".rs"):
                if "/tests/" in "/" + rel:
                    continue
                res["scan6"] += [(rel,) + h for h in scan_nonpy(_read(os.path.join(REPO_ROOT, rel)), rust=True)]
    for d in NONTEST_DIRS:
        for rel in _walk(d, ".py"):
            if _is_test_path(rel) or _is_vendored(rel):
                continue
            src = _read(os.path.join(REPO_ROOT, rel))
            res["scan1"] += [(rel,) + h for h in scan_nontest(src)]
            res["scan4"] += [(rel,) + h for h in scan_cache(src)]
    for d in TEST_DIRS:
        for rel in _walk(d, ".py"):
            src = _read(os.path.join(REPO_ROOT, rel))
            res["scan2"] += [(rel,) + h for h in scan_test_writers(src)]
            res["scan2b"] += [(rel,) + h for h in scan_test_tmpdir(src)]
    rels = []
    for e in TEXT_ENTRIES:
        if os.path.isdir(os.path.join(REPO_ROOT, e)):
            rels += [r for r in _walk(e, ".md")] + [r for r in _walk(e, ".txt")]
        elif os.path.isfile(os.path.join(REPO_ROOT, e)):
            rels.append(e)
    for rel in sorted(set(rels)):
        if _is_vendored(rel):
            continue
        res["scan3"] += [(rel,) + h for h in scan_text(_read(os.path.join(REPO_ROOT, rel)))]
    frels = []
    for e in FIXED_NAME_ENTRIES:
        if os.path.isdir(os.path.join(REPO_ROOT, e)):
            frels += list(_walk(e, ".md"))
        elif os.path.isfile(os.path.join(REPO_ROOT, e)):
            frels.append(e)
    for rel in sorted(set(frels)):
        res["scan5"] += [(rel,) + h for h in scan_fixed_names(_read(os.path.join(REPO_ROOT, rel)))]
    return res


def _unallowed(scan: str):
    return [h for h in all_hits()[scan] if "{}::{}".format(h[0], h[1]) not in ALLOWLIST]


def _fmt(hits) -> str:
    return "\n".join("  {}:{} [{}] {}".format(f, ln, kind, snip) for f, snip, ln, kind in hits)


# ---- tests -----------------------------------------------------------------------------------------------------------

class TreeScanTests(unittest.TestCase):
    """The live tree: every hit is allowlisted with a truthful reason, else the test is red and the hit is a real write to fix."""

    def test_scan1_non_test_code_has_no_unallowed_scratch_path_or_default_tempfile(self):
        bad = _unallowed("scan1")
        self.assertEqual(bad, [], "non-test code names a scratch root or uses tempfile without dir=; use `laiath_tmp` (or inline "
                                  "<root>/.laiath/tmp/<name>), or allowlist it with a truthful reason:\n" + _fmt(bad))

    def test_scan2_test_code_never_writes_under_a_scratch_root(self):
        bad = _unallowed("scan2")
        self.assertEqual(bad, [], "a test writes a literal scratch-root path; use tempfile (the runner sets TMPDIR) or tmp_path:\n" + _fmt(bad))

    def test_scan2b_test_code_never_points_its_own_tmpdir_at_a_scratch_root(self):
        bad = _unallowed("scan2b")
        self.assertEqual(bad, [], "a test sets TMPDIR/TEMP/TMP to a scratch-root literal or gettempdir():\n" + _fmt(bad))

    def test_scan3_instruction_text_has_no_write_aimed_at_a_scratch_root(self):
        bad = _unallowed("scan3")
        self.assertEqual(bad, [], "instruction text tells the reader to write under /tmp; use .laiath/tmp/ (mktemp -p, cp to it):\n" + _fmt(bad))

    def test_scan4_no_unallowed_outside_repo_cache_writer(self):
        bad = _unallowed("scan4")
        self.assertEqual(bad, [], "code locates or writes a user-level cache outside the checkout; use `laiath_tmp.cache_dir(...)` "
                                  "(`.laiath/cache`), or allowlist it with a `cache:`/`bootstrap:`/`remote:`/`read-only:` reason:\n" + _fmt(bad))

    def test_scan5_agent_text_has_no_fixed_shared_tmp_name(self):
        bad = _unallowed("scan5")
        self.assertEqual(bad, [], "agent instruction text names a fixed file under .laiath/tmp/; use "
                                  "`$(python3 .laiath/scripts/laiath_tmp.py --session-dir)/<name>`:\n" + _fmt(bad))


    def test_scan6_shell_and_rust_writers_are_allowlisted(self):
        bad = _unallowed("scan6")
        self.assertEqual(bad, [], "shell, batch, PowerShell or Rust code names a scratch root, a default mktemp, %TEMP%, temp_dir() or ~/.cache; "
                                  "use .laiath/tmp (mktemp -p), or allowlist it with a truthful reason:\n" + _fmt(bad))


class AllowlistTests(unittest.TestCase):

    def test_every_entry_has_an_allowed_reason_prefix_and_none_is_a_real_write(self):
        bad = [k for k, r in ALLOWLIST.items() if not r.startswith(ALLOWED_PREFIXES) or "real write" in r.lower() or len(r) < 20]
        self.assertEqual(bad, [], "allowlist entries need a reason that starts with one of {}:\n{}".format(ALLOWED_PREFIXES, "\n".join(bad)))

    def test_every_key_is_file_and_snippet_without_a_line_number(self):
        bad = [k for k in ALLOWLIST if "::" not in k or re.search(r"::\d+$", k) or re.search(r":\d+(::|$)", k.split("::", 1)[0])]
        self.assertEqual(bad, [], "allowlist keys are `<file>::<snippet>`:\n" + "\n".join(bad))

    def test_no_stale_entry(self):
        seen = {"{}::{}".format(h[0], h[1]) for hits in all_hits().values() for h in hits}
        stale = sorted(k for k in ALLOWLIST if k not in seen)
        self.assertEqual(stale, [], "allowlist entries that match nothing (remove them):\n" + "\n".join(stale))


class ControlTests(unittest.TestCase):
    """Positive controls: the scan flags a mutated input. Negative controls: it does not flag data, docstrings, `dir=` calls or helper calls."""

    def assertFlags(self, scan, src, n=1):
        got = scan(src)
        self.assertEqual(len(got), n, "expected {} hit(s) in {!r}, got {}".format(n, src, got))

    def assertClean(self, scan, src):
        self.assertEqual(scan(src), [], "expected no hit in {!r}".format(src))

    # scan 1
    def test_scan1_positive_controls(self):
        self.assertFlags(scan_nontest, 'x = "/tmp/a"\n')
        self.assertFlags(scan_nontest, 'x = "/var/tmp/a"\n')
        self.assertFlags(scan_nontest, 'x = "/dev/shm/a"\n')
        self.assertFlags(scan_nontest, 'x = f"/tmp/{n}"\n')
        self.assertFlags(scan_nontest, 'import tempfile\nd = tempfile.mkdtemp()\n')
        self.assertFlags(scan_nontest, 'import tempfile as tf\nd = tf.NamedTemporaryFile()\n')
        self.assertFlags(scan_nontest, 'from tempfile import mkstemp\nd = mkstemp(suffix=".x")\n')
        self.assertFlags(scan_nontest, 'import tempfile\nd = tempfile.mkdtemp(dir=None)\n')
        self.assertFlags(scan_nontest, 'import tempfile\nd = tempfile.gettempdir()\n')
        self.assertFlags(scan_nontest, 'import tempfile\nd = tempfile.gettempdir()\ne = tempfile.TemporaryDirectory()\n', n=2)

    def test_scan1_negative_controls(self):
        self.assertClean(scan_nontest, 'def f():\n    """writes /tmp/x"""\n    return 1\n')
        self.assertClean(scan_nontest, '"""module doc /tmp/x"""\n')
        self.assertClean(scan_nontest, '# a comment about /tmp/x\nx = 1\n')
        self.assertClean(scan_nontest, 'import tempfile\nd = tempfile.mkdtemp(dir=base)\n')
        self.assertClean(scan_nontest, 'import laiath_tmp\nd = laiath_tmp.mkdtemp()\n')
        self.assertClean(scan_nontest, 'x = ".laiath/tmp/a"\n')
        self.assertClean(scan_nontest, 'x = f"{base}/tmp/a"\n')
        self.assertClean(scan_nontest, 'import tempfile\nx = tempfile.tempdir\n')

    # scan 2
    def test_scan2_positive_controls(self):
        self.assertFlags(scan_test_writers, 'open("/tmp/x", "w")\n')
        self.assertFlags(scan_test_writers, 'open("/tmp/x", mode="a")\n')
        self.assertFlags(scan_test_writers, 'Path("/tmp/x").write_text("a")\n')
        self.assertFlags(scan_test_writers, 'Path("/var/tmp/x").mkdir()\n')
        self.assertFlags(scan_test_writers, 'os.makedirs("/tmp/d")\n')
        self.assertFlags(scan_test_writers, 'shutil.rmtree("/dev/shm/d")\n')
        self.assertFlags(scan_test_writers, 'shutil.copy(src, "/tmp/d")\n')
        self.assertFlags(scan_test_writers, 'tempfile.mkdtemp(dir="/tmp")\n')
        self.assertFlags(scan_test_writers, 'p = "/tmp/x"\nopen(p, "w")\n')

    def test_scan2_negative_controls(self):
        self.assertClean(scan_test_writers, 'assert x == "/tmp/a"\n')
        self.assertClean(scan_test_writers, 'self.assertEqual(p, "/tmp/a")\n')
        self.assertClean(scan_test_writers, 'open("/tmp/x")\n')
        self.assertClean(scan_test_writers, 'open("/tmp/x", "r")\n')
        self.assertClean(scan_test_writers, 'env = {"P": "/tmp/x"}\n')
        self.assertClean(scan_test_writers, 'tempfile.mkdtemp()\n')
        self.assertClean(scan_test_writers, 'open(os.path.join(d, "a"), "w")\n')
        self.assertClean(scan_test_writers, 'Path(d).write_text("/tmp/x")\n')
        self.assertClean(scan_test_writers, 'tempfile.mkdtemp(dir=d)\n')

    # scan 2b
    def test_scan2b_positive_controls(self):
        self.assertFlags(scan_test_tmpdir, 'env["TMPDIR"] = "/tmp/x"\n')
        self.assertFlags(scan_test_tmpdir, 'env = {"TMPDIR": "/tmp/a"}\n')
        self.assertFlags(scan_test_tmpdir, 'subprocess.run(c, env={"TMP": tempfile.gettempdir()})\n')
        self.assertFlags(scan_test_tmpdir, 'import tempfile\nenv = dict(TEMP=os.path.join(tempfile.gettempdir(), "z"))\n')
        self.assertFlags(scan_test_tmpdir, 'monkeypatch.setenv("TMPDIR", "/var/tmp/x")\n')

    def test_scan2b_negative_controls(self):
        self.assertClean(scan_test_tmpdir, 'env["TMPDIR"] = laiath_tmp.mkdtemp()\n')
        self.assertClean(scan_test_tmpdir, 'env = {"TMPDIR": d}\n')
        self.assertClean(scan_test_tmpdir, 'env = {"TMPDIR": tempfile.mkdtemp()}\n')
        self.assertClean(scan_test_tmpdir, 'assert env["TMPDIR"] == "/tmp/x"\n')
        self.assertClean(scan_test_tmpdir, 'env = {"HOME": "/tmp/x"}\n')

    # scan 3
    def test_scan3_positive_controls(self):
        for line in ("cp a.txt /tmp/x", "echo hi > /tmp/out", "echo hi >> /tmp/out", "mktemp /tmp/x.XXXX", "git worktree add /tmp/wt",
                     "tee /var/tmp/x", "tar x -C /tmp/d", "curl u -o /dev/shm/y", "git archive HEAD | tar x -C /tmp/a", "mv a /tmp/b"):
            self.assertFlags(scan_text, line + "\n")

    def test_scan3_negative_controls(self):
        for line in ("Never write to /tmp; use .laiath/tmp.", "cp a .laiath/tmp/x", "mktemp -p .laiath/tmp", "cp a ~/tmp/b",
                     "cp a $HOME/tmp/b", "x -> /tmp is the old place", "read the file /tmp/x", "cp a /tmpl/b", "cp a <root>/.laiath/tmp/x"):
            self.assertClean(scan_text, line + "\n")

    # scan 4
    def test_scan4_positive_controls(self):
        self.assertFlags(scan_cache, 'from pathlib import Path\nx = Path.home() / ".cache" / "x"\n', n=2)
        self.assertFlags(scan_cache, 'import os\nx = os.path.expanduser("~/foo")\n')
        self.assertFlags(scan_cache, 'x = os.environ.get("XDG_CACHE_HOME")\n')
        self.assertFlags(scan_cache, 'x = "$HOME/.cache/laiath"\n')
        self.assertFlags(scan_cache, 'x = f"{h}/.cache/laiath"\n')

    def test_scan4_negative_controls(self):
        self.assertClean(scan_cache, '"""the ~/.cache dir"""\n')
        self.assertClean(scan_cache, '# Path.home() / ".cache"\nx = 1\n')
        self.assertClean(scan_cache, 'x = laiath_tmp.cache_dir("refs")\n')
        self.assertClean(scan_cache, 'x = ".laiath/cache/refs"\n')
        self.assertClean(scan_cache, 'x = "cachet"\n')

    # scan 5
    def test_scan5_positive_controls(self):
        for line in ("run `x > .laiath/tmp/foo.log`", "bash .laiath/tmp/ra_sync.sh", "read .laiath/tmp/state.json now"):
            self.assertFlags(scan_fixed_names, line + "\n")

    def test_scan5_negative_controls(self):
        for line in ("tee .laiath/tmp/s/abc/foo.log", "$(python3 .laiath/scripts/laiath_tmp.py --session-dir)/foo.log",
                     "cp a .laiath/tmp/t/task/x.json", ".laiath/tmp/run/x.log", "git worktree add .laiath/tmp/worktrees/x.sh",
                     "mktemp -p .laiath/tmp", ".laiath/tmp/ holds x.log"):
            self.assertClean(scan_fixed_names, line + "\n")


class Scan6ControlTests(unittest.TestCase):

    def test_scan6_positive_controls(self):
        for line in ("echo x > /tmp/foo", "d=$(mktemp -d)", "cd /var/tmp/x", "cp a /dev/shm/b", "set D=%TEMP%\\x", "let d = std::env::temp_dir();",
                     "ls ~/.cache/x", "mkdir $HOME/.cache/y", "S=${HOME}/.cache/z"):
            self.assertEqual(len(scan_nonpy(line + "\n", rust="temp_dir" in line)), 1, line)

    def test_scan6_negative_controls(self):
        for line in ("# echo x > /tmp/foo", "d=$(mktemp -d -p .laiath/tmp)", "d=$(mktemp --tmpdir=.laiath/tmp -d)", "x=$TMPDIR/tmp/a",
                     "// let p = \"/tmp/x\";", "echo $PREFIX/tmp"):
            self.assertEqual(scan_nonpy(line + "\n"), [], line)
        self.assertEqual(scan_nonpy('fn a() {}\n#[cfg(test)]\nmod t { fn b() { let p = "/tmp/x"; } }\n', rust=True), [])
        self.assertEqual(len(scan_nonpy('fn a() { let p = "/tmp/x"; }\n', rust=True)), 1)


def mirrors_plan_write_gate(task_laiath_prefixes, gate_roots) -> bool:
    return set(task_laiath_prefixes) == set(gate_roots)


class PinTests(unittest.TestCase):

    @staticmethod
    def _literal(rel: str, name: str):
        tree = ast.parse(_read(os.path.join(REPO_ROOT, rel)))
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
                return ast.literal_eval(n.value)
        raise AssertionError("{} not found in {}".format(name, rel))

    def test_sanctioned_scratch_prefixes_mirror_plan_write_gate(self):
        """`task_laiath.SANCTIONED_SCRATCH_PREFIXES` is the in-repo read-access list for `task.py add-context --allow-scratch`: it names the in-repo roots `plan-write-gate.py` `scratch_roots` builds (both files carry a pin comment naming each other)."""
        mine = set(self._literal(".laiath/scripts/task_laiath.py", "SANCTIONED_SCRATCH_PREFIXES"))
        gate_src = _read(os.path.join(REPO_ROOT, ".claude/hooks/plan-write-gate.py"))
        gate = {".laiath/{}/".format(n) for n in ("tmp", "cache") if '".laiath" / "{}"'.format(n) in gate_src}
        self.assertTrue(mirrors_plan_write_gate(mine, gate), "task_laiath {} != in-repo roots of plan-write-gate scratch_roots {}".format(sorted(mine), sorted(gate)))

    def test_pin_control_notices_a_drifted_prefix_set(self):
        gate = (".laiath/tmp/", ".laiath/cache/")
        self.assertTrue(mirrors_plan_write_gate(gate, gate))
        self.assertFalse(mirrors_plan_write_gate((".laiath/tmp/",), gate))                       # a root dropped
        self.assertFalse(mirrors_plan_write_gate(gate + ("/opt/",), gate))                       # a root added


if __name__ == "__main__":
    unittest.main()
