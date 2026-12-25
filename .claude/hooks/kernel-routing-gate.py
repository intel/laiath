#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Kernel Routing Gate — PreToolUse Hook for Task / Agent dispatch.

Enforces the rule: SYCL-ESIMD kernel DESIGN and IMPLEMENTATION must go through
the `kernel-design-impl` agent (which loads only .harness/INDEX-kernel.md), not
the general implement/check agents.

`debug` is intentionally NOT gated here. Diagnosis/root-cause work always goes
to `debug` regardless of whether the bug happens to live in SYCL kernel source
— `debug` has the most debugging-specific knowledge (the debug decision tree,
the reproduce/rank/confirm workflow) and routing kernel-adjacent bugs around it
just to satisfy this gate wastes a diagnosis pass and tokens. `debug`'s own
agent definition already carries the narrower, correct boundary: it may READ
and diagnose SYCL kernel source, but must not EDIT it — the fix/design for a
confirmed SYCL kernel root cause still belongs to `kernel-design-impl`. That
boundary is enforced by `debug`'s own scope discipline, not by blocking its
dispatch.

This is the hard-enforcement backstop for the routing rule documented in
.laiath/workflow.md. Per-Edit enforcement is impossible (Edit hooks don't
carry the dispatching agent's identity), so the feasible gate is here at
dispatch time, where `subagent_type` + the task `prompt` are both visible.

Detection is deliberately conservative: it only blocks when an implement/check
dispatch's prompt clearly concerns SYCL/ESIMD kernel work (the sycl kernel
source path, a kernel source filename, or the `esimd` token; a bare `sycl`
prose word is NOT a signal). Cargo/cfg
FEATURE-FLAG mentions of `sycl` (e.g. `--features sycl,http`, `feature = "sycl"`)
are scrubbed out first, so ordinary host-side build config no longer trips the
gate. If detection is still a false positive, add the literal override marker
[kernel-routing:override]  to the dispatch prompt and the gate will allow it
through.

This gate also enforces a second, unconditional rule: a `Task`/`Agent` dispatch
naming a built-in Claude Code agent (or omitting `subagent_type` entirely) is
always denied, regardless of prompt content. Built-in agents bypass
`inject-subagent-context.py` (task context, specs, skill routing) entirely, so
the dispatch must be redirected to one of this repo's own agents instead.

Hook input  (stdin JSON): { "tool_name": "Task"|"Agent",
                            "tool_input": { "subagent_type": "...",
                                            "prompt": "..." } }
Hook output (stdout JSON, only when blocking):
  { "hookSpecificOutput": { "hookEventName": "PreToolUse",
                            "permissionDecision": "deny",
                            "permissionDecisionReason": "..." } }
`permissionDecisionReason` holds what was blocked plus the re-dispatch / override guidance
(this is what Claude reads).
Allow = exit 0 with no output.
An internal hook error fails open, visibly and recorded (_hook_errors).
"""

import json
import os
import re
import sys

NAME = "kernel-routing-gate"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(
            sys.stdout.detach(), encoding="utf-8", errors="replace"
        )

KERNEL_AGENT = "kernel-design-impl"
# `debug` is deliberately excluded: diagnosis always goes to `debug`, kernel or
# not — see the module docstring. Only implementation-authoring agents are
# gated here.
GATED_AGENTS = {"implement", "check"}
OVERRIDE_MARKER = "[kernel-routing:override]"

# Built-in Claude Code agent types (and a missing/empty subagent_type) that
# bypass inject-subagent-context.py entirely -- see the module docstring's
# second rule. Matching is exact and case-sensitive, so "Plan" (built-in) is
# denied while this repo's "plan" agent is not.
BUILTIN_AGENTS = {"general-purpose", "Explore", "Plan", "claude", "statusline-setup", "claude-code-guide"}
AGENTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agents")

# Strong signals that the dispatched work IS SYCL/ESIMD kernel design or impl.
# Path: any reference to the kernel source tree (absolute, relative, or fwd/back
# slashes) — NOT requiring the laiath/crates/ prefix, so "laiath-kernels/sycl/x"
# matches too.
SYCL_PATH_RE = re.compile(r"laiath-kernels[/\\]sycl", re.IGNORECASE)
# R6f: a bare `sycl` prose token is NOT a kernel signal (host-side vocabulary);
# only `esimd`, the kernel path, or a kernel filename deny.
ESIMD_TOKEN_RE = re.compile(r"\besimd\b", re.IGNORECASE)

# Cargo / cfg FEATURE-FLAG mentions of `sycl` are NOT kernel work -- they are
# ordinary build config that appears on host-side dispatches (`--features
# sycl,http`, `feature = "sycl"`, `cfg(feature = "sycl")`). Left in, the bare
# `sycl` token above matched them and produced false-positive DENYs on non-kernel
# tasks (a harness-test run: all token hits were feature flags, 0 kernel
# paths/filenames). These spans are scrubbed out before detection so only genuine
# kernel signals (the sycl kernel source path, a kernel filename, an `esimd`
# token in prose) can trigger the gate.
FEATURE_FLAG_RE = re.compile(
    r"--features[=\s]+\S+"                 # --features sycl,http
    r"|--all-features"
    r"|features\s*=\s*\[\s*\"[^\]]*\]"     # features = ["sycl", "http"]  (Cargo.toml)
    r"|feature\s*=\s*\"[^\"]*\""           # feature = "sycl"  (cfg attr / Cargo)
    r"|cfg\s*\(\s*(?:all|any|not|feature)\b[^)]*\)",  # cfg(feature=…)/cfg(all(…))
    re.IGNORECASE,
)

# A NEGATED mention of sycl/esimd in prose (e.g. "non-sycl", "no SYCL/.sycl/.cpp
# kernel source", "does not touch any .sycl/.cpp kernel source") is explicitly
# saying kernel work is NOT happening -- the opposite of the signal the bare
# SYCL_TOKEN_RE check is meant to catch. Left in, these tripped a false-positive
# DENY (harness-test #1490 WP2b: "...any other non-sycl, non-GPU test targets..."
# denied a plain host-side dispatch because `\bsycl\b` matches after the hyphen).
# Scrubbed out next, alongside the feature-flag scrub, so only genuine
# (non-negated) kernel signals survive. Path/filename signals are untouched --
# a negation phrase never precedes a real kernel source path/filename. `negated`
# is included alongside no/not/without/never so a prompt ABOUT this scrub itself
# (e.g. "ignores negated sycl/esimd mentions") is also recognized as discussing
# the tokens rather than requesting kernel work.
NEGATED_KERNEL_RE = re.compile(
    r"\bnon-(?:sycl|esimd)\b"
    r"|\b(?:no|not|without|never|negated)\s+(?:touch\w*\s+)?(?:any\s+)?(?:sycl|esimd|\.sycl)\b"
    r"(?:\s*/\s*\.?(?:sycl|esimd|cpp|hpp)\b)*",
    re.IGNORECASE,
)

# Relative to repo root: the SYCL kernel source directory whose filenames we
# scan the prompt for (catches "fix attention.cpp" with no sycl/esimd token).
SYCL_SRC_DIR = os.path.join("laiath", "crates", "laiath-kernels", "sycl")

# Dispatch prompts routinely open with "Repo: <path>" (the convention used
# throughout this session's own Agent dispatches) to tell the subagent which
# checkout it's working in. When that stated repo is clearly NOT this repo and
# NOT the kernel source tree, a bare `sycl`/`esimd` PROSE mention is almost
# always ordinary toolchain vocabulary (SYCL AOT compile deps, oneAPI/icpx/
# ocloc packaging, a Dockerfile comment) rather than kernel design/impl work --
# e.g. a CI-tooling-repo task describing "the oneAPI compiler package (icpx/
# dpcpp) does NOT bundle ocloc" tripped the bare-token check even though it
# never touched a single kernel file (see .claude/hooks/tests/
# test_kernel_routing_gate.py::CrossRepoFalsePositiveTests for the exact
# reproduction). Path/filename signals below are NOT suppressed by this --
# a genuine kernel edit is still caught even if the prompt (wrongly) claims a
# different repo.
OTHER_REPO_HINT_RE = re.compile(
    r"(?:^|\n)\s*Repo:\s*([`\"]?)([A-Za-z]:[\\/][^\s`\"]+|/[^\s`\"\n]+)\1",
    re.IGNORECASE,
)


def _prompt_targets_other_repo(prompt: str, repo_root: str) -> bool:
    m = OTHER_REPO_HINT_RE.search(prompt)
    if not m:
        return False
    stated = os.path.normpath(m.group(2)).replace("\\", "/").lower()
    root = os.path.normpath(repo_root).replace("\\", "/").lower()
    if stated.startswith(root):
        return False
    if "laiath-kernels" in stated:
        return False
    return True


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


def _current_task_is_pr_review(repo_root: str) -> bool:
    """True only when the session task pointer (legacy `.laiath/.current-task` only without a sid) names a task whose meta.task_type is pr-review."""
    try:
        import _task_pointer
        rel = _task_pointer.read_current_task(repo_root) or ""
        if not rel:
            return False
        with open(os.path.join(repo_root, rel, "task.json"), encoding="utf-8") as f:
            meta = (json.load(f) or {}).get("meta")
        return isinstance(meta, dict) and meta.get("task_type") == "pr-review"
    except (OSError, ValueError, AttributeError):
        return False


def _repo_agent_types() -> list[str]:
    """Sorted stems of this repo's own agent definitions (.claude/agents/*.md)."""
    try:
        return sorted(
            fn[:-3] for fn in os.listdir(AGENTS_DIR) if fn.endswith(".md")
        )
    except OSError:
        return []


def _kernel_source_basenames(repo_root: str) -> set[str]:
    """Basenames of .cpp/.hpp files under the SYCL kernel dir (e.g. attention.cpp).
    A prompt that names one of these is doing kernel work even with no sycl token."""
    d = os.path.join(repo_root, SYCL_SRC_DIR)
    names: set[str] = set()
    try:
        for fn in os.listdir(d):
            if fn.endswith((".cpp", ".hpp")):
                names.add(fn)
    except OSError:
        pass
    return names


def is_sycl_kernel_work(prompt: str, repo_root: str) -> bool:
    # Remove Cargo/cfg feature-flag mentions of `sycl` first so they cannot be
    # mistaken for kernel work (see FEATURE_FLAG_RE). Genuine kernel signals -- the
    # kernel source path, a kernel filename, or an `esimd`/`sycl` token in prose --
    # survive the scrub and still trigger.
    scrubbed = FEATURE_FLAG_RE.sub(" ", prompt)
    # Negated sycl/esimd prose is scrubbed next (see NEGATED_KERNEL_RE) so a
    # "non-sycl" / "no SYCL kernel" mention cannot trigger the bare-token check
    # below. Path/filename signals are unaffected by this scrub.
    scrubbed = NEGATED_KERNEL_RE.sub(" ", scrubbed)
    if SYCL_PATH_RE.search(scrubbed):
        return True
    # Filename mention: match each kernel basename as a standalone token so a
    # substring of a longer identifier doesn't trigger.
    for name in _kernel_source_basenames(repo_root):
        if re.search(r"(?<![\w.])" + re.escape(name) + r"(?![\w])", scrubbed, re.IGNORECASE):
            return True
    # The bare `esimd` PROSE token (bare `sycl` no longer counts) is the weakest signal (no path, no
    # filename) -- suppress it when the prompt itself declares a different,
    # non-kernel repo as its target (see OTHER_REPO_HINT_RE above).
    if ESIMD_TOKEN_RE.search(scrubbed) and not _prompt_targets_other_repo(prompt, repo_root):
        return True
    return False


def _deny(reason: str, recovery: str = "", data=None) -> None:
    """Deny with `reason` + `recovery` as the text Claude reads; the deny is recorded (record_deny)."""
    record_deny(NAME, "deny", data, reason)
    hso = {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": repeat_form(NAME, data, reason + (("\n" + recovery) if recovery else "")),
    }
    output = {
        "hookSpecificOutput": hso,
    }
    print(json.dumps(output, ensure_ascii=False))
    sys.exit(0)


def _route(data: dict) -> None:
    fault_point(NAME)
    if data.get("tool_name") not in ("Task", "Agent"):
        sys.exit(0)

    tool_input = data.get("tool_input", {}) or {}
    subagent_type = (tool_input.get("subagent_type") or "").strip()
    prompt = tool_input.get("prompt") or ""

    if not subagent_type or subagent_type in BUILTIN_AGENTS:
        repo_agents = ", ".join(_repo_agent_types())
        shown = repr(subagent_type) if subagent_type else "(missing)"
        reason = (
            f"kernel-routing-gate: denied (builtin-agent) \u2014 subagent_type {shown} "
            "is a built-in Claude Code agent; it bypasses "
            "inject-subagent-context.py (task context, specs, skill routing)."
        )
        recovery = (f"NEXT: re-dispatch with one of this repo's agents: {repo_agents}.\n"
                    "STOP: a built-in agent type is never accepted; do not dispatch it again.")
        _deny(reason, recovery, data)

    if subagent_type not in GATED_AGENTS:
        sys.exit(0)
    if OVERRIDE_MARKER in prompt:
        sys.exit(0)
    # A pr-review check is read-only on repo code (plan-write-gate
    # `_pr_review_rule` confines its writes to the task dir), so a kernel path in
    # its prompt is review subject matter, not kernel authorship.
    repo_root = find_repo_root(data.get("cwd") or os.getcwd())
    if subagent_type == "check" and re.search(
            r"^\s*CHECK-MODE:\s*pr-review\b", prompt, re.M) and _current_task_is_pr_review(repo_root):
        sys.exit(0)
    if not is_sycl_kernel_work(prompt, repo_root):
        sys.exit(0)

    reason = (
        f"kernel-routing-gate: denied (kernel-route) \u2014 this dispatch targets `{subagent_type}` but the task "
        "concerns SYCL-ESIMD kernel design/implementation "
        "(laiath/crates/laiath-kernels/sycl); per the routing rule in "
        ".laiath/workflow.md that work MUST go through the "
        f"`{KERNEL_AGENT}` agent, which loads only the kernel skill index "
        "(.harness/INDEX-kernel.md)."
    )
    recovery = (
        f"NEXT: re-dispatch with subagent_type \"{KERNEL_AGENT}\".\n"
        f"DETAIL: if this is genuinely NOT kernel design/impl (e.g. host-side Rust glue "
        f"that merely mentions SYCL), add the marker {OVERRIDE_MARKER} to the "
        "prompt and re-dispatch `" + subagent_type + "`.\n"
        "STOP: do not add the marker to real kernel work; if the same dispatch is denied twice, report it."
    )
    _deny(reason, recovery, data)


def main() -> None:
    data = None
    try:
        try:
            _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
            if not _raw.strip():
                sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
            data = json.loads(_raw)
        except Exception as e:
            hook_error(NAME, e, None, "open")  # never break dispatch on a parse error
        try:
            import _task_pointer as _tpp
            _tpp.set_payload(data)
        except Exception:
            pass
        _route(data)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, data if isinstance(data, dict) else None, "open")


if __name__ == "__main__":
    main()
