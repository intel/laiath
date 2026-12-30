#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S-591 validation-status tracker: result tracking for validation-testset.yaml.

Usage:
    python3 validation_status.py stamp <task-dir>
    python3 validation_status.py append <task-dir> <run-record>
    python3 validation_status.py build <task-dir>
    python3 validation_status.py required <task-dir> [--base SHA]
    python3 validation_status.py impact <task-dir> [--target ID,ID]
    python3 validation_status.py promote <task-dir> [--target ID,ID]
    python3 validation_status.py replay <task-dir> <case-id> --output <file>
    python3 validation_status.py run <task-dir> <case-id> [--timeout SECONDS] [--force]
    python3 validation_status.py lint <task-dir>
    python3 validation_status.py redteam <task-dir> [--verify [--only plan|check]]

`stamp` records the current HEAD sha, a deps-scoped diff fingerprint to
<task-dir>/.validation-stamp.json
(and stdout) — run once before an execution-agent dispatch (runner).

`append` adds one line to <task-dir>/validation-runs.jsonl for a single case
result. <run-record> is a JSON object (or a path to a JSON file containing
one) with at least "case" and "outcome"; commit/fingerprint/tier/
def_hash are auto-filled from the last `stamp` and the case's yaml
definition when the caller omits them, so an execution-agent dispatch only needs to
report {"case": "<id>", "outcome": "PASS|FAIL", "artifact": "<path>"}.

`build` regenerates <task-dir>/validation-status.json from
validation-testset.yaml + validation-runs.jsonl: latest-per-case state
(fresh|stale|not_run), stale reasons, and the tier0/tier1/tier2/all gate_ready summary.

`required` is the fail-closed gate check (S-591 enforcement L2/L4): a task
dir with no validation-testset.yaml is only allowed to skip the gate if
nothing under the default deps changed vs a resolvable base commit.

`lint` runs `validation_lint.lint_testset` (S-591 round 4, plan.md
`09-28-validation-ladder-debug-roi` §4) over validation-testset.yaml and
prints `[TESTSET LINT] <error|warning> <id> <case>: <msg>` per finding,
exiting 1 iff any error fired. `build` folds the same findings into
`lint_errors`/`lint_warnings` and `gate_ready`; `run` refuses (exit 6,
`--force` overrides) a case with a G1/S*-severity error attributed to it,
before doing anything else (including the GPU probe). It also refuses a case
carrying a `driver-without-replay-case` / `driver-without-selftest` error.
`--force` never overrides tier0-red (a tier1/tier2 case needs green tier0). `--force` is user-only: `run` refuses it (exit 6) when LAIATH_HEADLESS_GOAL=1.

`redteam` splits the DEMAND lines of <task-dir>/testset-redteam*.md into a
dispose bucket (BLOCK/HIGH/untagged) and a checklist bucket (MED/LOW); each
`ASSUMPTION RT-<id> ... | UNVERIFIED` line is an extra uncapped dispose row;
`--verify` reports ids not yet dispositioned in plan.md / check-findings.md
(exit 3 if any); `--verify --only plan` also prints `RT-OPEN NEW <id> red-team` for a case or
wp/ brief absent from the REVIEWED-CASES / REVIEWED-WPS lines of the red-team files. It never writes files.

`run` executes ONE case's `run.cmd` in-process (S-591 enforcement L3):
stamps if stale, runs the command with output redirected to a log file
(never the terminal), classifies PASS/FAIL from the exit code (downgrading
to INCONCLUSIVE if `evidence_required` patterns don't all match the log),
appends the result, rebuilds validation-status.json, and prints one summary
line.

GPU machine targeting (S-591 enforcement L7/L8): a case's `machine:
gpu|local|any` (validation-testset.md §2a) is defaulted from its bucket +
run.cmd when unset. `machine: gpu` cases run through a probe-then-sync-then-
exec protocol configured by `LAIATH_GPU_EXEC`/`LAIATH_GPU_MACHINE`/
`LAIATH_GPU_PROBE`/`LAIATH_GPU_EXPECT`/`LAIATH_GPU_SYNC`; missing/failed
preflight steps record INCONCLUSIVE with a reason (`no-gpu-exec`, `no-gpu`,
`remote-stale`, `stamp-changed`, `infra-interrupted`, `target-down`, `gpu-skipped`, `no-positive-evidence`) instead of
a false PASS. `LAIATH_GPU_STATUS` (prints one `TARGET <kind>` line) and
`LAIATH_GPU_RECOVER` (prints `ENSURE ok|fail ...`; at most `LAIATH_GPU_RECOVER_MAX`
= 2 calls per outage, 4 per task) let a failed sync/probe/exec tell a lost
target from a sync bug and recover it inside the same call; exhausted
recovery prints `INFRA-ABORT ...` and exits 8 (state in <task>/infra.json).
`LAIATH_GPU_BOOT_ID` (the session's boot-id baseline, a lowercase uuid) makes a boot id
that differs after a target loss end GPU work with infra kind `host-rebooted` (no RECOVER call,
`INFRA host-rebooted ...` then INFRA-ABORT, exit 8); unset / not a uuid / same id / no BOOT line
keep today's outcomes.
`state: abort` is terminal for the task and is reset only by deleting `<task>/infra.json`
once the target is healthy again.
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
import contextlib
import copy
import fnmatch
import functools
import hashlib
import io
import json
import os
import posixpath
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from common.git_context import _run_git_command
from common.paths import get_repo_root
from validation_lint import canon_pid, perf_pid, PERF_RUNNER_TOKEN, PY_PORTABLE, _knobs, _flat, lint_testset, _argv_map, _hashable, evidence_test_names, weakening_findings, _driver_texts, _case_cmds, declared_passes, is_tier0, TIERS
from scope_validate import load_scope, deliverables, component_ids
import child_env
import laiath_tmp
import pr_review
import pr_run_env
import gpu_target
import remote_guard
import repo_ult
import task_base
import sweep_state

STAMP_FILE = ".validation-stamp.json"


def _my_box() -> str | None:
    """Box of this process (`LAIATH_GPU_BOX`); None / primary = the primary box."""
    b = (os.environ.get(gpu_target.BOX_ENV) or "").strip()
    return None if b in ("", gpu_target.PRIMARY) else b


def _stamp_path(task_dir: Path) -> Path:
    """Per-box stamp file (RT-14): the primary keeps the legacy name."""
    return task_dir / sweep_state.marker_names(_my_box())["stamp"]
RUNS_FILE = "validation-runs.jsonl"
STATUS_FILE = "validation-status.json"
TESTSET_FILE = "validation-testset.yaml"
# A no-testset task declares a rename-only maintenance change here (`required` MAINT outcome, plan.md 18.2).
MAINT_RENAME_FILE = "maint-rename.yaml"
RUNS_DIR = "runs"
# Results made on an uncommitted case scope (R12): never in the committed files.
PENDING_FILE = "validation-pending.jsonl"
KEYS_FILE = "validation-keys.json"
PENDING_HISTORY_FILE = "validation-pending-history.jsonl"
VERIFY_STATUS_FILE = "validation-status.verify.json"
# Taxonomy bucket counted as "GPU E2E (API)" in `summary.rates` (R13).
GPU_E2E_BUCKET = "GPU E2E (with API)"

# _diff_fingerprint of a clean scope (no diff, no untracked files).
EMPTY_FP = hashlib.sha256(b"").hexdigest()

# `required`'s default deps when no validation-testset.yaml exists yet to
# supply its own deps/deps_exclude (validation-testset.md §7a floor).
REQUIRED_DEFAULT_DEPS = ["laiath/**", "workloads/**"]
REQUIRED_DEFAULT_DEPS_EXCLUDE = ["doctor/**", "**/*.md"]

ACCEPTED_OUTCOMES = {"PASS", "FAIL", "INCONCLUSIVE"}

# A driver that cannot judge (noise over its cap, box guard refusal) exits with this code (EX_TEMPFAIL);
# it is recorded INCONCLUSIVE, not FAIL.
DRIVER_INCONCLUSIVE_EXIT = 75

# S-591 result-tracking taxonomy (skill §7b): stage-slug -> top bucket.
# Matched against a case's provenance.pid by longest-prefix.
_SLUG_BUCKETS: dict[str, str] = {
    "ci/t1-unit": "ult/kernel",
    "suite/t2-mock": "ult/kernel",
    "conf/s586/renderer": "ult/kernel",
    "suite/linux-perf": "ult/GPU bench (non-API)",
    "ci/gpu-smoke": "GPU E2E (with API)",
    "ci/api-test": "GPU E2E (with API)",
    "suite/t3-e2e": "GPU E2E (with API)",
    "suite/perf": "GPU E2E (with API)",
    "suite/wl11": "GPU E2E (with API)",
    "suite/wl-qwen38": "GPU E2E (with API)",
    "suite/linux-e2e-wl07": "GPU E2E (with API)",
    "suite/linux-e2e-wl13": "GPU E2E (with API)",
    "suite/replay": "GPU E2E (with API)",
    "me/2a": "GPU E2E (with API)",
    "me/2b": "GPU E2E (with API)",
    "me/2c": "GPU E2E (with API)",
    "me/row5": "GPU E2E (with API)",
    "conf/s586/tierA": "GPU E2E (with API)",
    "conf/s586/tierB": "GPU E2E (with API)",
    "catalog/none": "unclassified",
    "harness/unit": "harness",
}


def _classify_pid(pid: str) -> tuple[str, str]:
    """Return (bucket, stage_slug) for a case's provenance.pid.

    A leading `new/` prefix (validation-testset.md's pid convention for new
    cases, `new/<stage-slug>/<key>@<profile>`) is stripped before matching so
    new cases classify by their stage slug like catalog ones.
    Longest-prefix match against the known stage-slugs; bfcl/<category>
    uses its first two pid segments as a dynamic slug (the 2nd level = the
    BFCL category). Anything else lands in
    unclassified, keyed by its own pid, so it surfaces instead of being
    silently forced into one of the three real buckets.
    """
    canon = canon_pid(pid)
    core = canon[4:] if canon.startswith("new/") else canon
    for slug in sorted(_SLUG_BUCKETS, key=len, reverse=True):
        if core == slug or core.startswith(slug + "/"):
            return _SLUG_BUCKETS[slug], slug
    if core.startswith("bfcl/"):
        segments = core.split("/")
        return "GPU E2E (with API)", "/".join(segments[:2])
    return "unclassified", pid


# GPU machine targeting (S-591 enforcement L7/L8, validation-testset.md §2a).
_GPU_SIG_RE = r"--features[= ]\S*\bsycl\b|-p\s+laiath-kernels\b|esimd|LAIATH_TEST_GPU=1|tests_e2e|/v1/"
_GPU_SKIP_RE = r"SKIP:? .*GPU|skipping GPU-touching test|scores too large for GPU memory"
# C-SKIP (plan.md §19.2): class-level self-skip signals, no test name, token list or ISA. Static skips
# (cargo `ignored`, ctest Disabled / Not Run, pytest XFAIL) are not signals.
# `SKIP_REASON:` is the form the runner and scope cards tell a driver to print, so both forms count.
_SKIP_LINE_RE = re.compile(r"^[ ]*(?:\[[^\]\r\n]*\][ ]*)*SKIP(?:_REASON)?:[ ]*\S", re.M)
# Every signal is anchored at the start of an output line, so skip text a harness echoes inside a longer line
# (a dict / repr dump, a quoted fixture) is never read as a self-skip. (c) allows a line head of a libtest
# `test <name> ... ` prefix (--nocapture interleave), `[...]` tags and a `---` decoration.
_GPU_SKIP_LINE_RE = re.compile(
    r"^[ \t]*(?:test \S+ \.\.\. )?(?:\[[^\]\r\n]*\][ \t]*)*(?:-+[ \t]*)?(?:" + _GPU_SKIP_RE + ")", re.M)
_RUNNER_SKIP_RES = tuple(re.compile(p, re.M) for p in (
    r"^SKIPPED \[\d+\]",
    r"^[ \t]*\S+::\S+ SKIPPED\b",
    r"^=+ .*\b[1-9]\d* skipped\b",
    r"^OK \(.*\bskipped=[1-9]",
    r"^[ \t]*\d+/\d+ +Test +#\d+: .*\*\*\*Skipped",
    r"^PER-TEST-SUMMARY .*\bself_skip=[1-9]",
))


def _skip_line(output: str, m: "re.Match[str]") -> str:
    """The whole output line holding match `m`, trimmed to 120 chars."""
    start = output.rfind("\n", 0, m.start()) + 1
    end = output.find("\n", m.end())
    return output[start:end if end >= 0 else len(output)].strip()[:120]


def _gate_skip(case_or_row: Any) -> str | None:
    """The `gate.skip` regex of a case or an RA row, or None."""
    gate = case_or_row.get("gate") if isinstance(case_or_row, dict) else None
    skip = gate.get("skip") if isinstance(gate, dict) else None
    return skip if isinstance(skip, str) and skip else None


def _self_skip_reason(output: str, declared: str | None = None) -> str | None:
    """The trimmed first line that shows the test skipped itself for a missing capability, else None.
    Signals in order: (a) `declared` (the row's gate.skip, re.M); (b) a `SKIP:` or `SKIP_REASON:` line; (c) `_GPU_SKIP_RE`
    at a line head; (d) a runner's own runtime-skip outcome line. Never a match inside a longer echoed line."""
    if declared:
        try:
            m = re.search(declared, output, re.M)
        except re.error:
            m = None
        if m:
            return _skip_line(output, m)
    for rx in (_SKIP_LINE_RE, _GPU_SKIP_LINE_RE, *_RUNNER_SKIP_RES):
        m = rx.search(output)
        if m:
            return _skip_line(output, m)
    return None
# D3 (strict, locked): a `machine: gpu` cargo-test case must declare at least
# one evidence_required pattern that looks like a positive pass assertion
# (not just "the binary printed something"), else it's INCONCLUSIVE without
# ever executing.
_GPU_POSITIVE_EVIDENCE_HINT_RE = r"(?:\\?\.){3}\s*ok|test result:\s*ok"
_MACHINE_VALUES = ("gpu", "local", "any")

# R6: network/infra signatures make a FAIL INCONCLUSIVE (machine-error), unless
# the output also carries a real test/compile failure signature.
_INFRA_RE = re.compile(
    r"error: failed to download|spurious network error|Could(?:n't| not) resolve host"
    r"|failed to get .* as a dependency|network failure seems to have happened",
    re.I,
)
_REAL_FAIL_RE = re.compile(
    r"^test result: FAILED|panicked at|^error\[E\d+\]|^error: could not compile"
    r"|^=+ .*\b\d+ failed\b|^FAILED \S", re.M
)
# R8/R9 (K3): a driver's own `INFRA <kind>` last line is infrastructure, not a verdict.
# HG-018: a run whose command never executed the case (its own driver file is missing).
_NEVER_RAN_RE = re.compile(r"^(?:.*[\\/])?python[\w.]*?(?:\.exe)?: can't open file .*\[Errno 2\]")
_INFRA_LINE_RE = re.compile(r"^INFRA (\S+)(.*)$")
_INFRA_TOOL_KINDS = ("recovering", "recovered", "host-rebooted")

_SSH_TRANSPORT_RE = re.compile(
    r"ssh: connect to host|Connection to .* closed|client_loop:|Timeout, server .* not responding"
    r"|packet_write_wait|Connection reset by|Broken pipe|kex_exchange_identification"
    r"|^INFRA infra-interrupted", re.M)


def _remote_rc_outcome(machine: str, exec_wrapper: str | None, exit_code: int | None, timed_out: bool,
                       outcome: str, out_tail: str, after_rc: int | None) -> tuple[str, str | None]:
    """ssh rc 255 on a remote gpu run is `infra-interrupted` (rerunnable), never FAIL, only with positive transport
    evidence: an ssh line in the output tail or a 255 from the follow-up exec; a real-failure signature keeps FAIL."""
    if (machine == "gpu" and exec_wrapper and exec_wrapper != "local" and exit_code == 255
            and not timed_out and outcome == "FAIL" and not _REAL_FAIL_RE.search(out_tail or "")
            and (_SSH_TRANSPORT_RE.search(out_tail or "") or after_rc == 255)):
        return "INCONCLUSIVE", "infra-interrupted"
    return outcome, None


def _infra_reason(output: str) -> str | None:
    """`infra:<kind>` when the last non-empty non-`[validation_status]` line is
    `INFRA <kind>`, the kind is not a tool kind, and no real-failure signature is
    in the output or in a locally readable `log=<path>` named by that line."""
    last = None
    for ln in output.splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("[validation_status]"):
            last = ln
    m = _INFRA_LINE_RE.match(last or "")
    if not m or m.group(1) in _INFRA_TOOL_KINDS or _REAL_FAIL_RE.search(output):
        return None
    lm = re.search(r"\blog=(\S+)", m.group(2))
    if lm:
        try:
            lp = Path(lm.group(1))
            if lp.is_file() and _REAL_FAIL_RE.search(lp.read_text(encoding="utf-8", errors="replace")):
                return None
        except OSError:
            pass
    return f"infra:{m.group(1)}"


def _never_ran_reason(output: str, exit_code: object) -> str | None:
    """`never-ran: driver missing` only for the driver's own missing-file exit: exit 2, the
    last non-empty non-`[validation_status]` line is the interpreter's can't-open-file
    line, and no real test failure signature is in the output."""
    if exit_code != 2:
        return None
    last = None
    for ln in output.splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("[validation_status]"):
            last = ln
    if last and _NEVER_RAN_RE.match(last) and not _REAL_FAIL_RE.search(output):
        return "never-ran: driver missing"
    return None


# D4 (S-591 round 3): PERF_RATIO parser;
# contract: validation-testset.md §7b.
_PERF_NUM = r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?'
_PERF_RATIO_RE = re.compile(
    r'^[ \t]*PERF_RATIO[ \t]+(?P<metric>[A-Za-z_][\w.-]*)=(?P<value>' + _PERF_NUM + r')'
    r'[ \t]+base=(?P<base>' + _PERF_NUM + r')[ \t]+ratio=(?P<ratio>' + _PERF_NUM + r')\b',
    re.MULTILINE)


def _fmt_num(x: Any) -> str:
    """Render a metric number for `metric_failures` strings without a
    spurious trailing `.0` on whole floats (e.g. `200.0` -> `"200"`)."""
    if isinstance(x, float) and x == int(x):
        return str(int(x))
    return str(x)


# H0 (me_perf_roofline.py): the prefill clock line of the same run, PERF_CLOCK (measured) or PERF_CLOCK_WARN (no
# valid clock, assumed factor 0.75). Carried onto the prefill PERF_RATIO rows as `clock` so stage-exit / EXIT-REPORT
# show it; a warning never fails the case.
_PERF_CLOCK_RE = re.compile(r'^[ \t]*(?P<kind>PERF_CLOCK|PERF_CLOCK_WARN)[ \t]+prefill[ \t]+(?P<rest>.*?)[ \t]*\r?$',
                            re.MULTILINE)


def _parse_perf_clock(text: str) -> dict | None:
    """Last PERF_CLOCK / PERF_CLOCK_WARN prefill line -> {warn, factor, median_mhz, ref_mhz, reason, run}."""
    hit = None
    for m in _PERF_CLOCK_RE.finditer(text or ""):
        hit = m
    if hit is None:
        return None
    kv = dict(re.findall(r'(\w+)=(\S+)', hit.group("rest")))
    out: dict = {"warn": hit.group("kind") == "PERF_CLOCK_WARN"}
    for k in ("factor", "median_mhz", "ref_mhz"):
        try:
            out[k] = float(kv[k])
        except (KeyError, ValueError):
            out[k] = None
    out["reason"] = kv.get("reason")
    out["run"] = kv.get("run")
    return out


_PERF_HEATSOAK_RE = re.compile(r'^[ \t]*PERF_HEATSOAK\b', re.MULTILINE)
_PERF_INVALID_RE = re.compile(r'^[ \t]*PERF_POINT_INVALID\b', re.MULTILINE)
_PERF_LOWN_RE = re.compile(r'^[ \t]*PERF_CLOCK_WARN\b[^\n]*\blow-n\b', re.MULTILINE)
_PERF_POINT_RE = re.compile(r'^[ \t]*PERF_POINT[ \t]', re.MULTILINE)


def _perf_trust(text: str) -> dict:
    """Trust flags of one perf run log (WP-HARNESS-STAB-2 T1): PERF_HEATSOAK, PERF_POINT_INVALID, PERF_CLOCK_WARN
    low-n, and the number of PERF_POINT lines. Absent lines -> all false, requests None. STAB-3c extends this
    function (the single place that parses trust lines)."""
    text = text or ""
    n = len(_PERF_POINT_RE.findall(text))
    return {"heatsoak": bool(_PERF_HEATSOAK_RE.search(text)),
            "invalid": bool(_PERF_INVALID_RE.search(text)),
            "low_n": bool(_PERF_LOWN_RE.search(text)),
            "requests": n or None,
            "wall_state": _perf_wall(text).get("state", "unknown")}


def _perf_wall(text: str) -> dict:
    """STAB-3c: the run's PERF_WALL_SUMMARY via the one parser (perf_wall.parse_summary); an import failure or a
    log without the line is state unknown."""
    try:
        import perf_wall
        return perf_wall.parse_summary(text or "")
    except Exception:  # noqa: BLE001 - sensor module unavailable = unknown, never a failed run
        return {"state": "unknown", "reason": "no-parser"}


def _parse_perf_ratio(text: str) -> list[dict]:
    """Parse PERF_RATIO lines (validation-testset.md §7b) into a list of dicts.

    Returns float values in log order; `nan`/`inf` lines don't match the
    strict numeric pattern and are dropped. Prefill rows carry the run's
    `clock` (PERF_CLOCK / PERF_CLOCK_WARN) when the log has one; every row
    carries the run's `trust` flags."""
    out: list[dict] = []
    clock = _parse_perf_clock(text)
    trust = _perf_trust(text)
    wall = _perf_wall(text)
    for m in _PERF_RATIO_RE.finditer(text or ""):
        try:
            row = {
                "metric": m.group("metric"),
                "value": float(m.group("value")),
                "base": float(m.group("base")),
                "ratio": float(m.group("ratio")),
            }
        except ValueError:
            continue
        if clock is not None and re.search(r'(^|\.)prefill(-|$)', row["metric"]):
            row["clock"] = clock
        row["trust"] = dict(trust)
        row["wall"] = dict(wall)
        out.append(row)
    return out


# WP2 (plan.md `09-28-validation-ladder-debug-roi` §3/§5): driver output
# contract line for phase timings, character-identical across cases: `PHASE
# <name> <seconds>s`. Parsed unconditionally (like PERF_RATIO), regardless of
# outcome.
_PHASE_RE = re.compile(r'^[ \t]*PHASE[ \t]+(\S+)[ \t]+([\d.]+)s[ \t]*\r?$', re.MULTILINE)

# Driver output contract line for the effective server argv (validation-testset.md
# §5a): `SERVER_ARGV <shell-quoted argv>`, once per server start.
_SERVER_ARGV_RE = re.compile(r'^[ \t]*SERVER_ARGV[ \t]+(.*)$', re.MULTILINE)

# Flags every shared launcher adds itself (never part of the resolver's
# declared `server.argv` — validation-testset.md:227-232). Tolerated in the
# echoed argv (dropped from the flag-set comparison) when NOT declared, but
# still subject to the duplicate-flag check on the full logged argv.
_LAUNCHER_FLAGS = ("--gguf", "--host", "--port")

# `${VAR}` / `${VAR:-default}` or the bare `$VAR` form (testsets write `$LAIATH_MODEL_DIR/...` too; the shell
# expands both the same way before the driver echoes SERVER_ARGV).
_SHELL_VAR_RE = re.compile(r"\$(?:\{[A-Za-z_][A-Za-z0-9_]*(?::?-[^}]*)?\}|[A-Za-z_][A-Za-z0-9_]*)")


def _argv_value_matches(logged: str | None, declared: str | None) -> bool:
    """A declared path value with a `${VAR:-default}` or bare `$VAR` placeholder (the model-dir convention probe
    also uses, e.g. `${LAIATH_MODEL_DIR:-}/<dir>/<gguf>`) matches the echoed value with the placeholder as any
    prefix text; `\\` and `/` count as the same separator. Values without a placeholder stay exact."""
    if logged is None or declared is None or not _SHELL_VAR_RE.search(declared):
        return False
    parts = _SHELL_VAR_RE.split(declared.replace("\\", "/"))
    pattern = ".*".join(re.escape(p) for p in parts)
    return re.fullmatch(pattern, logged.replace("\\", "/")) is not None


def _parse_phases(text: str) -> dict[str, float]:
    """Parse `PHASE <name> <seconds>s` lines (plan.md §3) into `{name: sec}`."""
    phases: dict[str, float] = {}
    for m in _PHASE_RE.finditer(text or ""):
        try:
            phases[m.group(1)] = float(m.group(2))
        except ValueError:
            continue
    return phases


def _gpu_sig_match(cmd: str) -> bool:
    return bool(re.search(_GPU_SIG_RE, cmd or ""))


def _default_machine(bucket: str, cmd: str) -> str:
    """L7 bucket + run.cmd default for an unset `machine:` field."""
    if bucket in ("ult/GPU bench (non-API)", "GPU E2E (with API)"):
        return "gpu"
    if bucket == "ult/kernel":
        return "gpu" if _gpu_sig_match(cmd) else "local"
    if bucket == "harness":
        return "local"
    return "any"


def _resolve_machine(case: dict, bucket: str) -> str:
    return case.get("machine") or _default_machine(bucket, (case.get("run") or {}).get("cmd") or "")


def _machine_error(case: dict, bucket: str) -> str | None:
    """L7 validator guard: explicit `machine` contradicting the run.cmd/bucket."""
    explicit = case.get("machine")
    cmd = (case.get("run") or {}).get("cmd") or ""
    if explicit is not None and explicit not in _MACHINE_VALUES:
        # A typo (e.g. `GPU`, `gpus`) would otherwise resolve to a non-gpu
        # machine and silently skip GPU targeting.
        return f"machine: {explicit!r} is not one of {'|'.join(_MACHINE_VALUES)}"
    if explicit in ("local", "any") and _gpu_sig_match(cmd):
        return f"machine: {explicit} but run.cmd matches the gpu signature regex ({_GPU_SIG_RE})"
    if bucket in ("ult/GPU bench (non-API)", "GPU E2E (with API)") and explicit and explicit != "gpu":
        return f"bucket {bucket!r} requires machine: gpu, got machine: {explicit!r}"
    return None


def _has_positive_gpu_evidence(case: dict) -> bool:
    for ev in case.get("evidence_required") or []:
        if re.search(_GPU_POSITIVE_EVIDENCE_HINT_RE, ev.get("pattern", "")):
            return True
    return False


def _import_yaml() -> Any:
    try:
        import yaml  # type: ignore
    except ImportError:
        print(
            "validation_status: pyyaml is required. Install with: pip install pyyaml",
            file=sys.stderr,
        )
        sys.exit(2)
    return yaml


def _resolve_task_dir(task_dir_arg: str, repo_root: Path) -> Path:
    p = Path(task_dir_arg)
    p = p if p.is_absolute() else repo_root / p
    if p.is_dir():
        _pr_bind(p, repo_root)  # pr-review task: bind the two roots for every subcommand (R1-A)
        try:
            gpu_target.apply(p, os.environ)  # per-task GPU target recorded mid-session
            _err = gpu_target.box_error(p, os.environ)
        except Exception:
            _err = None
        if _err:
            print(_err, file=sys.stderr)
            sys.exit(2)
    return p


def _args_task_dir(args: Any) -> Path | None:
    """The task dir `_apply_task_gpu_target` resolved from `args.task_dir`, or None."""
    td = getattr(args, "task_dir", None)
    if not td:
        return None
    try:
        p = Path(td)
        p = p if p.is_absolute() else get_repo_root() / p
        return p if p.is_dir() else None
    except Exception:  # noqa: BLE001
        return None


def _apply_task_gpu_target(args: Any) -> None:
    """Fill LAIATH_GPU_EXEC/SYNC from `<task>/gpu-target.json` before the run sampler starts."""
    td = getattr(args, "task_dir", None)
    if not td:
        return
    try:
        p = Path(td)
        p = p if p.is_absolute() else get_repo_root() / p
        if p.is_dir():
            gpu_target.apply(p, os.environ)
            _err = gpu_target.box_error(p, os.environ)
        else:
            _err = None
    except Exception:
        _err = None
    if _err:
        print(_err, file=sys.stderr)
        sys.exit(2)


def _require_testset_file(task_dir: Path) -> Path | None:
    """`lint`/`build`/`summary`/`run` all need the same "file missing" check
    before loading — this is checked separately from `_load_testset`'s return
    value because a *present* file that parses to `None`/a list/a scalar
    (empty file, YAML list/scalar root) must NOT be treated as "missing"; it
    is a testset-level G4 finding instead (see `lint_testset`)."""
    p = task_dir / TESTSET_FILE
    if not p.is_file():
        print(f"validation_status: {p} not found", file=sys.stderr)
        return None
    return p


def _load_testset(task_dir: Path) -> dict | None:
    yaml = _import_yaml()
    p = task_dir / TESTSET_FILE
    if not p.is_file():
        return None
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception as e:  # yaml.YAMLError, OSError
        print(f"validation_status: failed to parse {p}: {e}", file=sys.stderr)
        sys.exit(2)


def _load_deps(task_dir: Path) -> tuple[list[str], list[str]]:
    testset = _load_testset(task_dir)
    if not testset:
        return [], []
    return testset.get("deps") or [], testset.get("deps_exclude") or []


def _case_deps(case: dict, testset: dict) -> tuple[list[str], list[str]]:
    deps = case.get("deps") or testset.get("deps") or []
    excl = list(testset.get("deps_exclude") or []) + list(case.get("deps_exclude") or [])
    return deps, excl


def _case_fingerprint(repo_root: Path, case: dict, testset: dict) -> str | None:
    """Case-scoped fingerprint, or None when the case has no own deps (task-level stamp applies)."""
    if not case.get("deps") and not case.get("deps_exclude"):
        return None
    return _diff_fingerprint(repo_root, *_case_deps(case, testset))


def _outside_repo(dep: str) -> bool:
    """A dep path outside this repo (git rejects an absolute one as a pathspec, rc 128).

    A relative dep resolves against the repo root (`../x` is outside)."""
    p = Path(dep)
    root = get_repo_root().resolve()
    try:
        return not (p if p.is_absolute() else root / p).resolve().is_relative_to(root)
    except OSError:
        return True


def _pathspecs(deps: list[str], deps_exclude: list[str]) -> list[str]:
    # Deps outside the repo are not pinned.
    own = [d for d in (deps or []) if not _outside_repo(d)]
    if deps and not own:
        specs = [":(exclude)*"]  # matches no path in this repo
    else:
        specs = own or ["."]
    specs.extend(f":(exclude){e}" for e in (deps_exclude or []) if not _outside_repo(e))
    # harness runtime files (machine liveness and the target a live run publishes beside it, plan K10) are never
    # case inputs; .gitignore names them, a repo without that line must not fingerprint them either
    specs.append(":(exclude).laiath/.machine-liveness.json*")
    return specs


_EXT_NOTES_PRINTED: set[str] = set()


def _note_once(line: str) -> None:
    """Print a stderr note at most once per process (`_compute_status` runs many times per process)."""
    if line not in _EXT_NOTES_PRINTED:
        _EXT_NOTES_PRINTED.add(line)
        print(line, file=sys.stderr)


def _note_abs_deps(testset: object) -> None:
    """Print `ABS-DEPS-UNPINNED <n>` once per process when the testset has absolute deps (files outside the repo are not pinned)."""
    deps: list = []
    if isinstance(testset, dict):
        deps = list(testset.get("deps") or [])
        for c in testset.get("cases") or []:
            if isinstance(c, dict):
                deps.extend(c.get("deps") or [])
    n = sum(1 for d in deps if isinstance(d, str) and re.match(r"^(?:[A-Za-z]:)?/", d.replace("\\", "/")))
    if n:
        _note_once(f"ABS-DEPS-UNPINNED {n}: absolute testset deps are not pinned")


# pr-review two roots (plan.md D3, R1-A, RT-1): `(trusted repo_root, intake worktree, rel task dir)` once `_pr_bind`
# bound this process to a pr-review task, else None. A record's measured paths (everything outside `.laiath/tasks/`)
# are read in the worktree, its task-dir paths in the trusted root, whichever of the two roots a caller passes.
_PR_TREES: tuple[Path, Path, str] | None = None
_PR_BOUND_FOR: str | None = None  # resolved task dir of the last `_pr_bind` attempt (idempotence key)
_TASKS_PREFIX = ".laiath/tasks"


def _same_dir(a: Path | str, b: Path | str) -> bool:
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except OSError:
        return False


def _pr_split(root: Path) -> Path | None:
    """The trusted root when this process is bound and `root` is the trusted root or the worktree, else None
    (a third root, e.g. a sibling checkout, is never split)."""
    if _PR_TREES and not _same_dir(_PR_TREES[0], _PR_TREES[1]) and (
        _same_dir(root, _PR_TREES[0]) or _same_dir(root, _PR_TREES[1])
    ):
        return _PR_TREES[0]
    return None


def _measure_root(root: Path) -> Path:
    """The intake worktree when `root` is one of the two bound roots, else `root` itself."""
    return _PR_TREES[1] if _pr_split(root) is not None else root


def _pr_bind(task_dir: Path, repo_root: Path, force: bool = False) -> bool:
    """Pure read: bind `_PR_TREES` for a pr-review task whose intake worktree passes `_pr_review_tree` (no env apply,
    no confirm). Idempotent per task dir unless `force`. An unbound pr-review task prints `PR-TREES-UNBOUND <why>` once."""
    global _PR_TREES, _PR_BOUND_FOR
    key = str(Path(task_dir).resolve())
    if not force and _PR_BOUND_FOR == key:
        return _PR_TREES is not None
    _PR_TREES = None
    _PR_BOUND_FOR = key
    if not pr_run_env.is_pr_review(task_dir):
        return False
    wt, why = _pr_review_tree(task_dir)
    rel = _rel_task_dir(Path(task_dir), repo_root)
    if why is None and not rel:
        why = "task-dir-outside-root the task dir is not under the trusted checkout"
    if why is not None or wt is None:
        _note_once(f"PR-TREES-UNBOUND {why}")
        return False
    _PR_TREES = (Path(repo_root), Path(wt), rel)
    return True


def _is_task_dep(spec: str) -> bool:
    n = posixpath.normpath(str(spec).replace("\\", "/"))
    return n == _TASKS_PREFIX or n.startswith(_TASKS_PREFIX + "/")


def _spec_path(spec: str) -> str:
    """The path part of a pathspec (magic prefix `:(exclude)` etc. stripped)."""
    s = str(spec)
    if s.startswith(":(") and ")" in s:
        return s[s.index(")") + 1:]
    return s


def _pr_specs(specs: list[str]) -> tuple[list[str], list[str]]:
    """Split a pathspec list (deps, or `_pathspecs` output with excludes) of a bound task into (measured specs for the
    worktree, task specs for the trusted root). A bare `.` contributes the rel task dir to the task half and excludes
    `.laiath/tasks` from the measured half. An empty half means "no diff on that side"."""
    rel = _PR_TREES[2] if _PR_TREES else ""
    pos = [s for s in specs if not str(s).startswith(":(exclude")]
    exc = [s for s in specs if str(s).startswith(":(exclude")]
    dot = any(posixpath.normpath(_spec_path(s).replace("\\", "/")) == "." for s in pos)
    t_pos = [s for s in pos if _is_task_dep(s)]
    m_pos = [s for s in pos if not _is_task_dep(s)]
    if dot and rel and rel not in t_pos:
        t_pos.append(rel)
    t_exc = [s for s in exc if _is_task_dep(_spec_path(s))]
    m_exc = [s for s in exc if s not in t_exc]
    measured = (m_pos + m_exc + ([f":(exclude){_TASKS_PREFIX}"] if dot else [])) if (m_pos or not pos) else []
    task = (t_pos + t_exc) if t_pos else []
    return measured, task


def _tree_halves(t: str) -> tuple[str, str | None, bool]:
    """(measured tree, task tree or None, is_pair) of a tree value: `pr2:<m>:<t or ->`; `HEAD` is both halves; any
    other value is a measured half with no task half."""
    if t == "HEAD":
        return "HEAD", "HEAD", True
    if isinstance(t, str) and t.startswith("pr2:"):
        parts = t.split(":", 2)
        if len(parts) == 3 and parts[1]:
            return parts[1], (None if parts[2] in ("", "-") else parts[2]), True
    return t, None, False


def _diff_fingerprint(repo_root: Path, deps: list[str], deps_exclude: list[str]) -> str:
    """sha256 of the deps-scoped working-tree diff (tracked + untracked). On a bound pr-review task the
    task-dir paths are hashed from the trusted root and the rest from the worktree."""
    trusted = _pr_split(repo_root)
    if trusted is None:
        return _diff_fingerprint_at(repo_root, deps, deps_exclude)
    m_specs, t_specs = _pr_specs(_pathspecs(deps, deps_exclude))
    h = hashlib.sha256()
    if m_specs:
        h.update(_fingerprint_specs(_PR_TREES[1], m_specs).encode("ascii"))
    if t_specs:
        h.update(b"TRUSTED\n")
        h.update(_fingerprint_specs(trusted, t_specs).encode("ascii"))
    return h.hexdigest()


def _diff_fingerprint_at(repo_root: Path, deps: list[str], deps_exclude: list[str]) -> str:
    return _fingerprint_specs(repo_root, _pathspecs(deps, deps_exclude))


def _fingerprint_specs(repo_root: Path, specs: list[str]) -> str:
    h = hashlib.sha256()

    _, diff_out, _ = _run_git_command(["diff", "HEAD", "--"] + specs, cwd=repo_root)
    h.update(diff_out.encode("utf-8", errors="replace"))

    _, status_out, _ = _run_git_command(
        ["status", "--porcelain", "--untracked-files=all", "--"] + specs, cwd=repo_root
    )
    untracked = sorted(line[3:] for line in status_out.splitlines() if line.startswith("??"))
    for rel in untracked:
        h.update(f"UNTRACKED:{rel}\n".encode("utf-8"))
        try:
            h.update((repo_root / rel).read_bytes())
        except OSError:
            pass

    return h.hexdigest()


def _git_env(args: list[str], cwd: Path, env: dict[str, str]) -> tuple[int, str, str]:
    """`git <args>` with extra environment (the shared helper takes none)."""
    proc = subprocess.run(
        ["git"] + args, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
        errors="replace", env={**os.environ, **env}, stdin=subprocess.DEVNULL,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _all_specs(testset: object) -> list[str]:
    """Union of testset `deps` and every case's `deps` (no excludes; empty -> ["."]).

    A case without own deps under a testset without deps scopes to the whole
    repo (`_pathspecs`), so the snapshot must too. Deps outside the repo are
    dropped (a case whose deps are all outside adds no spec, never widens to
    "."); an empty union means no `git add` (see `_snapshot`)."""
    if not isinstance(testset, dict):
        return ["."]
    specs = list(testset.get("deps") or [])
    for c in testset.get("cases") or []:
        if isinstance(c, dict):
            if not testset.get("deps") and not c.get("deps"):
                return ["."]
            specs.extend(s for s in (c.get("deps") or []) if s not in specs)
    return [s for s in dict.fromkeys(specs) if not _outside_repo(s)]


def _snapshot(repo_root: Path, specs: list[str]) -> str:
    """Tree value of the working tree restricted to `specs`. On a bound pr-review task: `pr2:<measured tree in the
    worktree>:<task tree in the trusted root, or - when no spec is a task path>`; "" when either half fails.
    Anything else: `_snapshot_one` (a plain tree sha)."""
    if _pr_split(repo_root) is None:
        return _snapshot_one(repo_root, specs)
    m_specs, t_specs = _pr_specs(specs)
    m_tree = _snapshot_one(_PR_TREES[1], m_specs)
    t_tree = _snapshot_one(_PR_TREES[0], t_specs) if t_specs else "-"
    return f"pr2:{m_tree}:{t_tree}" if m_tree and t_tree else ""


def _snapshot_one(repo_root: Path, specs: list[str]) -> str:
    """Tree sha of the working tree, restricted to `specs` (real index untouched).

    Every git call runs with `-c diff.ignoreSubmodules=dirty` (no status probe
    inside gitlinks; lossless, the parent tree keeps only a gitlink's commit sha)
    and a temp copy of the index as `GIT_INDEX_FILE`.
    1. `git add -A -- <specs>` (skipped when `specs` is empty); rc 0 -> 3.
    2. Otherwise per spec: (a) `git add -A -- <spec>` rc 0 -> next; (b) `git ls-files
       -c -o --exclude-standard -- <spec>` rc 0 and empty -> the spec matches no file
       (or lies inside a submodule): drop it; (b2) the spec has only tracked files (`ls-files -o
       --exclude-standard` empty, e.g. force-added files under a gitignored dir, whose pathspec `git add`
       refuses as ignored even with `-A`) and `git add -u -- <spec>` rc 0 -> next; (c) else exclude the spec's gitlinks
       (`ls-files -s` mode 160000) with `:(exclude,literal)<g>` and retry the add,
       then `git add -- :(literal)<g>` per gitlink (rc ignored: a readable nested
       repo records its moved HEAD, an unreadable one keeps its index entry);
       (d) still failing: rebuild the temp index with `git read-tree HEAD` and run
       1-2c once more; still failing: one stderr line and return "".
    3. `git write-tree`. Returns "" when git cannot produce a tree."""
    rc, out, _ = _run_git_command(["rev-parse", "--git-path", "index"], cwd=repo_root)
    if rc != 0:
        return ""
    idx = Path(out.strip())
    if not idx.is_absolute():
        idx = repo_root / idx
    fd, tmp = laiath_tmp.mkstemp(prefix="laiath-index-")
    os.close(fd)
    try:
        if idx.is_file():
            # copy2 keeps the index mtime: git's racy-clean check compares entry
            # mtimes to it, a fresh mtime makes a same-size edit look clean.
            shutil.copy2(idx, tmp)
        else:
            os.unlink(tmp)
        env = {"GIT_INDEX_FILE": tmp}
        cfg = ["-c", "diff.ignoreSubmodules=dirty"]

        def git(args: list[str]) -> tuple[int, str, str]:
            return _git_env(cfg + args, repo_root, env)

        def add_specs() -> str:
            rc_add, _, _ = git(["add", "-A", "--"] + specs) if specs else (0, "", "")
            if rc_add != 0:
                for spec in specs:
                    rc_a, _, err = git(["add", "-A", "--", spec])
                    if rc_a == 0:
                        continue
                    rc_l, listed, err_l = git(["ls-files", "-c", "-o", "--exclude-standard", "--", spec])
                    if rc_l == 0 and not listed.strip():
                        continue
                    rc_o, untracked, _ = git(["ls-files", "-o", "--exclude-standard", "--", spec])
                    if rc_o == 0 and not untracked.strip() and git(["add", "-u", "--", spec])[0] == 0:
                        continue
                    gitlinks: list[str] = []
                    if rc_l == 0:
                        rc_s, staged, err_l = git(["ls-files", "-s", "-z", "--", spec])
                        if rc_s == 0:
                            for ent in staged.split("\0"):
                                meta, _, path = ent.partition("\t")
                                if meta.startswith("160000") and path:
                                    gitlinks.append(path)
                    if rc_l != 0 or not gitlinks:
                        err = err_l or err
                    else:
                        rc_r, _, err = git(
                            ["add", "-A", "--", spec] + [f":(exclude,literal){g}" for g in gitlinks]
                        )
                        if rc_r == 0:
                            for g in gitlinks:
                                git(["add", "--", f":(literal){g}"])
                            continue
                    first = (err.strip().splitlines() or [""])[0]
                    return f"validation_status: snapshot: git add failed for {spec}: {first}"
            return ""

        line = add_specs()
        if line:
            os.unlink(tmp)
            rc_t, _, _ = git(["read-tree", "HEAD"])
            if rc_t == 0:
                line = add_specs()
            if line:
                print(line, file=sys.stderr)
                return ""
        rc_w, tree, _ = git(["write-tree"])
        return tree.strip() if rc_w == 0 else ""
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _snapshot_commit(repo_root: Path, tree: str) -> str:
    """Deterministic commit object for `tree` (parent HEAD, fixed identity and
    dates): same (tree, HEAD) -> same sha. Returns "" on failure. On a bound pr-review task the commit is made in
    the worktree from the measured half of `tree`."""
    tree = _tree_halves(tree)[0]
    repo_root = _measure_root(repo_root)
    env = {}
    for who in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{who}_NAME"] = "laiath-verify"
        env[f"GIT_{who}_EMAIL"] = "laiath-verify@localhost"
        env[f"GIT_{who}_DATE"] = "2000-01-01T00:00:00+0000"
    rc, out, _ = _git_env(
        ["commit-tree", tree, "-p", "HEAD", "-m", "laiath verify snapshot"], repo_root, env
    )
    return out.strip() if rc == 0 else ""


def _py_norm(data: bytes) -> bytes | None:
    """AST-normalised form of Python source (comments, blank lines, line endings
    and docstrings ignored); None when it does not parse (caller treats as changed)."""
    try:
        tree = ast.parse(data)
    except (SyntaxError, ValueError, RecursionError):
        return None
    try:
        if b"__doc__" not in data:
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = node.body
                    if (
                        body
                        and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)
                    ):
                        node.body = body[1:]
        dump = ast.dump(tree)
    except RecursionError:
        return None
    first = data.split(b"\n", 1)[0].rstrip(b"\r")
    shebang = first if first.startswith(b"#!") else b""
    return shebang + b"\n" + dump.encode("utf-8")


_WS = " \t\n\r\x0b\x0c"
_RS_DOC_MARKERS = (b"clap", b"pyo3", b"missing_docs", b"unused_doc_comments", b"rustdoc")


def _rs_norm(data: bytes, keep_docs: bool) -> bytes | None:
    """Comment-stripped form of Rust source (comments and whitespace amount/kind
    ignored, literals/attributes/code kept verbatim); None on any unterminated or
    ambiguous construct (caller treats as changed). Doc comments are kept when
    `keep_docs`; otherwise only their text is dropped and each leaves an outer/inner
    marker, because adding, removing or moving one can break the build (E0585, E0753)."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if text.startswith("\ufeff"):
        text = text[1:]
    text = text.replace("\r\n", "\n")
    n = len(text)
    out: list[str] = []
    state = {"space": False}

    def emit(piece: str) -> None:
        if state["space"] and out:
            out.append(" ")
        state["space"] = False
        out.append(piece)

    def doc_piece(seg: str, inner: bool) -> str:
        # a bare CR inside a doc comment is a rustc error, so keep such text verbatim
        if keep_docs or "\r" in seg:
            return seg
        # closing NUL makes the marker self-delimiting: "/** d */!x" != "/*! d */x"
        return "\0doc!\0" if inner else "\0doc\0"

    i = 0
    if text.startswith("#!") and not text[2:].lstrip(_WS).startswith("["):
        nl = text.find("\n")
        i = n if nl < 0 else nl
        emit(text[:i])
    while i < n:
        c = text[i]
        if c in _WS:
            state["space"] = True
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            seg = text[i:j]
            doc = (seg.startswith("///") and not seg.startswith("////")) or seg.startswith("//!")
            if doc:
                emit(doc_piece(seg, seg.startswith("//!")))
            else:
                state["space"] = True
            i = j
        elif text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth > 0:
                if text.startswith("/*", j):
                    depth += 1
                    j += 2
                elif text.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth > 0:
                return None
            seg = text[i:j]
            doc = (seg.startswith("/**") and not seg.startswith("/***") and seg != "/**/") or seg.startswith("/*!")
            if doc:
                emit(doc_piece(seg, seg.startswith("/*!")))
            else:
                state["space"] = True
            i = j
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                return None
            emit(text[i : j + 1])
            i = j + 1
        elif c == "'":
            if i + 1 >= n:
                return None
            nxt = text[i + 1]
            if nxt == "\\":
                j = i + 2
                if j >= n:
                    return None
                if text[j] == "u" and j + 1 < n and text[j + 1] == "{":
                    j = text.find("}", j)
                    if j < 0:
                        return None
                elif text[j] == "x":
                    j += 2
                j += 1
                if j >= n or text[j] != "'":
                    return None
                emit(text[i : j + 1])
                i = j + 1
            elif i + 2 < n and text[i + 2] == "'":
                emit(text[i : i + 3])
                i += 3
            elif nxt.isalpha() or nxt == "_":
                j = i + 1
                while j < n and (text[j].isalnum() or text[j] == "_"):
                    j += 1
                emit(text[i:j])
                i = j
            else:
                return None
        elif c.isalnum() or c == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            if word in ("r", "br", "cr") and j < n and text[j] in '#"':
                k = j
                while k < n and text[k] == "#":
                    k += 1
                if k < n and text[k] == '"':
                    term = '"' + "#" * (k - j)
                    end = text.find(term, k + 1)
                    if end < 0:
                        return None
                    emit(text[i : end + len(term)])
                    i = end + len(term)
                    continue
                if not (word == "r" and k - j == 1 and k < n and (text[k].isalpha() or text[k] == "_")):
                    return None
            emit(word)
            i = j
        else:
            emit(c)
            i += 1
    return b"rs\n" + (b"D" if keep_docs else b"N") + b"\n" + "".join(out).encode("utf-8")


_CPP_RAW_STRING = re.compile(r'(?<![\w])(?:u8|u|U|L)?R"')
_CPP_SPLICE = re.compile(r"\\[ \t\f\v]*\n")
_CPP_INCLUDE = re.compile(r"(?:#|%:)[ \t\f\v]*(?:include|include_next|import|embed)\b")
_CPP_DIRECTIVE_COMMENT = re.compile(r"(?:#|%:)[ \t\f\v]*/\*")
_CPP_WORD = re.compile(r"\w+")
_CPP_PPNUM = re.compile(r"\.?[0-9](?:[eEpP][+-]|'[0-9A-Za-z_]|[0-9A-Za-z_.])*")


def _cpp_norm(data: bytes) -> bytes | None:
    """Comment-stripped form of C/C++ source with its line structure kept (comments
    and whitespace amount/kind ignored, literals and #include lines verbatim);
    None on any unterminated or ambiguous construct (trigraph, raw string, literal
    spanning a line, bare CR = a clang line end, #embed/__has_embed header names):
    the caller then compares raw."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if text.startswith("\ufeff"):
        text = text[1:]
    text = text.replace("\r\n", "\n")
    if "\r" in text or "??/" in text or _CPP_RAW_STRING.search(text):
        return None
    text = _CPP_SPLICE.sub("", text)  # translation phase 2: line splicing
    if "__has_include" in text or "__has_embed" in text or _CPP_RAW_STRING.search(text):
        return None
    n = len(text)
    out: list[str] = []
    space = False

    def emit(piece: str) -> None:
        nonlocal space
        if space and out and out[-1] != "\n":
            out.append(" ")
        space = False
        out.append(piece)

    i = 0
    while i < n:
        c = text[i]
        if c == "\n":
            if out and out[-1] != "\n":
                out.append("\n")
            space = False
            i += 1
        elif c in " \t\f\v":
            space = True
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            space = True
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                return None
            i = j + 2
            space = True
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                if text[j] == "\n":
                    return None
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                return None
            emit(text[i : j + 1])
            i = j + 1
        elif c in "#%" and (not out or out[-1] == "\n") and _CPP_DIRECTIVE_COMMENT.match(text, i):
            return None
        elif c in "#%" and (not out or out[-1] == "\n") and _CPP_INCLUDE.match(text, i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            emit(text[i:j])
            i = j
        else:
            m = _CPP_PPNUM.match(text, i) if c in ".0123456789" else None
            if m is None and (c.isalnum() or c == "_"):
                m = _CPP_WORD.match(text, i)
            end = m.end() if m else i + 1
            emit(text[i:end])
            i = end
    while out and out[-1] == "\n":
        out.pop()
    return b"cpp\n" + "".join(out).encode("utf-8")


@functools.lru_cache(maxsize=512)
def _blob_bytes(repo_root: str, sha: str) -> bytes | None:
    try:
        res = subprocess.run(["git", "cat-file", "blob", sha], cwd=repo_root, capture_output=True)
    except OSError:
        return None
    return res.stdout if res.returncode == 0 else None


@functools.lru_cache(maxsize=512)
def _blob_norm(repo_root: str, sha: str, kind: str = "py") -> bytes | None:
    data = _blob_bytes(repo_root, sha)
    if data is None:
        return None
    if kind == "py":
        return _py_norm(data)
    if kind == "cpp":
        return _cpp_norm(data)
    if kind == "toml":
        return _toml_norm(data)
    return _rs_norm(data, kind == "rs_docs")


_RS_SEGMENT_SPLIT = re.compile(r"&&|\|\||;|\||\n")
_RS_RAW_CMD = re.compile(
    r"\bcargo\b.*?\s(fmt|clippy|doc|rustdoc)\b|\b(rustfmt|clippy-driver|rustdoc|cargo-fmt|cargo-clippy)\b"
    r"|\b(clang-format|git-clang-format|clang-tidy|run-clang-tidy)\b"
)
_RS_CARGO_TEST = re.compile(r"\bcargo\b.*?\s(test|t)\b")
_RS_TEST_SELECTOR = re.compile(
    r"--(lib|bins?|tests?|examples?|benches?|bench|all-targets)(?=[\s=]|$)"
)
_RS_DOC_FLAG = re.compile(r"--doc(?=[\s=]|$)")
_RS_DOC_ENV = re.compile(r"RUSTFLAGS|RUSTDOCFLAGS|-D\s*warnings")


def _case_rs_mode(case: dict) -> str:
    """`.rs` comparison mode from the case's run.cmd text: "raw" (fmt/clippy/doc
    and clang-format/clang-tidy read comments; compares C/C++ raw too), "docs" (doctests / deny-warnings: doc comments kept), else "code"."""
    run = case.get("run") if isinstance(case, dict) else None
    cmd = run.get("cmd") if isinstance(run, dict) else None
    if not isinstance(cmd, str):
        return "code"
    docs = bool(_RS_DOC_ENV.search(cmd))
    for seg in _RS_SEGMENT_SPLIT.split(cmd):
        seg = re.split(r"\s--(?:\s|$)", seg, maxsplit=1)[0]
        if _RS_RAW_CMD.search(seg):
            return "raw"
        if _RS_CARGO_TEST.search(seg) and (
            _RS_DOC_FLAG.search(seg) or not _RS_TEST_SELECTOR.search(seg)
        ):
            docs = True
    return "docs" if docs else "code"


_CPP_EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx")
_HARNESS_ROOTS = (".laiath/", ".claude/", ".harness/", "docs/")
_NON_ENGINE_EXTS = (".md", ".sh", ".yaml", ".yml", ".toml")
_BUILD_NAMES = frozenset({"Cargo.toml", "rust-toolchain.toml", "rust-toolchain"})
_ENGINE_TEXT_SPECS = ["*.rs", *("*" + e for e in _CPP_EXTS), "*Cargo.toml"]


def _toml_norm(data: bytes) -> bytes | None:
    """Comment/blank-line-insensitive form of a TOML manifest; None when not safely normalisable."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if "'''" in text or '"""' in text:
        return None
    lines = [
        ln.rstrip() for ln in text.replace("\r\n", "\n").split("\n")
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    return b"toml\n" + "\n".join(lines).encode("utf-8")


def _gpu_pins(case: dict) -> tuple[frozenset[str], str] | None:
    """None for a non-GPU case; else (exact own deps, run.cmd text) that pin non-engine paths."""
    pid = (case.get("provenance") or {}).get("pid") or ""
    if _resolve_machine(case, _classify_pid(str(pid))[0]) != "gpu":
        return None
    exact = frozenset(
        d for d in (case.get("deps") or [])
        if isinstance(d, str) and not d.startswith(":") and not any(c in d for c in "*?[")
    )
    cmd = (case.get("run") or {}).get("cmd")
    return exact, cmd if isinstance(cmd, str) else ""


@functools.lru_cache(maxsize=512)
def _engine_mentions_cached(repo_root: str, treeish: str, name: str) -> bool:
    rc, _out, _err = _run_git_command(
        ["grep", "-q", "-F", "-I", "-e", name, treeish, "--"] + _ENGINE_TEXT_SPECS, cwd=repo_root
    )
    return rc != 1  # 1 = no match; any error counts as referenced (fail-closed)


def _engine_mentions(repo_root: str, treeish: str, name: str) -> bool:
    """True when `name` occurs in any tracked engine text (.rs / C/C++ / Cargo.toml) at `treeish`."""
    if re.fullmatch(r"[0-9a-f]{40,64}", treeish):
        return _engine_mentions_cached(repo_root, treeish, name)
    rc, out, _ = _run_git_command(["rev-parse", "--verify", "-q", treeish + "^{tree}"], cwd=repo_root)
    if rc == 0 and re.fullmatch(r"[0-9a-f]{40,64}", out.strip()):
        return _engine_mentions_cached(repo_root, out.strip(), name)
    return _engine_mentions_cached.__wrapped__(repo_root, treeish, name)


def _gpu_ignored(root: str, a: str, b: str, path: str, pins: tuple[frozenset[str], str]) -> bool:
    """R12d: True when `path` is non-engine for a GPU case (plan §14.1 rules 1-4)."""
    base = posixpath.basename(path)
    if not (path.startswith(_HARNESS_ROOTS) or base.endswith(_NON_ENGINE_EXTS)):
        return False
    if base in _BUILD_NAMES or "/.cargo/" in "/" + path:
        return False
    exact, cmd = pins
    if path in exact or base in cmd:
        return False
    return not (_engine_mentions(root, a, base) or _engine_mentions(root, b, base))


_RS_INCLUDE_RE = re.compile(r'include_(?:str|bytes)!\s*\(\s*"([^"]+\.(?:rs|c|cc|cpp|cxx|h|hh|hpp|hxx))"')


@functools.lru_cache(maxsize=64)
def _rs_included_cached(repo_root: str, treeish: str) -> frozenset[str] | None:
    rc, out, _ = _run_git_command(
        [
            "grep", "-z", "-o", "-E",
            r'include_(str|bytes)![[:space:]]*\([[:space:]]*"[^"]+\.(rs|c|cc|cpp|cxx|h|hh|hpp|hxx)"',
            treeish, "--", "*.rs",
        ],
        cwd=repo_root,
    )
    if rc == 1:  # git grep: no match
        return frozenset()
    if rc != 0:  # unknown include set: caller compares every .rs raw
        return None
    found: set[str] = set()
    prefix = treeish + ":"
    for rec in out.split("\n"):
        head, sep, match = rec.partition("\0")
        m = _RS_INCLUDE_RE.search(match)
        if not sep or not m:
            continue
        includer = head[len(prefix):] if head.startswith(prefix) else head
        found.add(posixpath.normpath(posixpath.join(posixpath.dirname(includer), m.group(1))))
    return frozenset(found)


def _rs_included(repo_root: str, treeish: str) -> frozenset[str] | None:
    """`.rs` and C/C++ files pulled in as text by include_str!/include_bytes! from
    a `.rs` file (compared raw); None when git grep fails (all are then compared raw).
    Cached only for immutable object ids (symbolic names such as HEAD move)."""
    if re.fullmatch(r"[0-9a-f]{40,64}", treeish):
        return _rs_included_cached(repo_root, treeish)
    rc, out, _ = _run_git_command(["rev-parse", "--verify", "-q", treeish + "^{tree}"], cwd=repo_root)
    if rc == 0 and re.fullmatch(r"[0-9a-f]{40,64}", out.strip()):
        return _rs_included_cached(repo_root, out.strip())
    return _rs_included_cached.__wrapped__(repo_root, treeish)


_TEST_PIN_RE = re.compile(r"(?:^|/)crates/[^/]+/(tests|benches)/(.+\.rs)$")
_CARGO_RE = re.compile(r"(?:(?<![\w./$-])|(?<=[/\\]))cargo(?:\.exe)?(?![\w./-])", re.I)
_CARGO_WORD_RE = re.compile(r"[^\s\"',\[\]()]+")
_CARGO_TARGET_FLAGS = ("--tests", "--test", "--benches", "--bench", "--all-targets", "--profile")
_CARGO_RESTRICT_FLAGS = ("--lib", "--bins", "--bin", "--doc")


def _cargo_keeps(texts: list[str]) -> tuple[bool, bool]:
    """(keeps tests/, keeps benches/) over every `cargo <sub> ...` in `texts`. Fail-closed: a `$`,
    a backtick, a missing or unknown subcommand keeps both. No package filtering (plan C2/R6 item 3)."""
    keep_t = keep_b = False
    for text in texts:
        if re.search(r"\$\{?CARGO\b", text):
            return True, True
        for m in _CARGO_RE.finditer(text):
            line = re.split(r"[;&|\n]", text[m.end():], maxsplit=1)[0]
            words = [w for w in _CARGO_WORD_RE.findall(line) if not w.startswith("+")]
            if not words or any(re.search(r"[$`{}]", w) for w in words):
                return True, True
            sub, rest = words[0], words[1:]

            def _has(flags) -> bool:
                return any(w == f or w.startswith(f + "=") for w in rest for f in flags)

            if sub in ("test", "t", "nextest", "bench"):
                open_ = _has(_CARGO_TARGET_FLAGS) or not _has(_CARGO_RESTRICT_FLAGS)
                keep_t = keep_t or open_
                keep_b = keep_b or open_ or sub == "bench"
            elif sub in ("build", "check", "clippy", "run", "doc"):
                if _has(_CARGO_TARGET_FLAGS):
                    keep_t = keep_b = True
            else:
                return True, True
    return keep_t, keep_b


def _own_dep_matches(path: str, own_deps: list[str]) -> bool:
    """Glob-aware match of `path` against case-level deps; an unparsed dep shape counts as a match (keeps the path)."""
    for d in own_deps:
        if not isinstance(d, str) or d.startswith(":"):
            return True
        d = d.replace("\\", "/")
        if path == d or fnmatch.fnmatch(path, d):
            return True
        if d.endswith("/**") and path.startswith(d[:-2]):
            return True
        if d.endswith("/") and path.startswith(d):
            return True
        if "*" not in d and "?" not in d and "[" not in d and path.startswith(d + "/"):
            return True
    return False


def _test_pin_checker(repo_root: str, a: str, b: str, case: dict, task_dir: Path | None):
    """R6: returns f(path) -> True when a changed Rust test-only path cannot affect `case`."""
    own = [d for d in (case.get("deps") or [])]
    state: dict[str, tuple[bool, bool]] = {}

    def check(path: str) -> bool:
        m = _TEST_PIN_RE.search(path)
        if not m or _own_dep_matches(path, own):
            return False
        if "cargo" not in state:
            texts: list[str] = []
            for _kp, cmd in _case_cmds(case):
                texts.extend(_driver_texts(cmd, task_dir))
            state["cargo"] = _cargo_keeps(texts)
        keep_t, keep_b = state["cargo"]
        if keep_t if m.group(1) == "tests" else keep_b:
            return False
        names = {posixpath.basename(path)}
        parts = m.group(2).split("/")
        if len(parts) > 1:
            names.add(parts[0])
        return not any(_engine_mentions(repo_root, t, n) for n in names for t in (a, b))

    return check


def _tree_diff(
    repo_root: Path, a: str, b: str, specs: list[str], rs: str = "code",
    gpu: tuple[frozenset[str], str] | None = None,
    case: dict | None = None, task_dir: Path | None = None,
) -> tuple[int, list[str], str, list[str], list[str]]:
    """`_tree_diff_one` for an ordinary task. On a bound pr-review task (either of its two roots as `repo_root`) the
    measured specs are diffed in the worktree between the measured halves (`HEAD` = worktree HEAD) and the task specs in
    the trusted root between the task halves (`HEAD` = trusted HEAD); the lists are concatenated, rc is 1 when either
    side changed, the first rc other than 0/1 wins. A plain tree has no task half: task specs then count as changed.
    A `pr2:` tree while the task is unbound -> rc 1 with error text `pr-tree`."""
    if _pr_split(repo_root) is None:
        if "pr2:" in (str(a)[:4], str(b)[:4]):
            return 1, [], "pr-tree", [], []
        return _tree_diff_one(repo_root, a, b, specs, rs, gpu, case, task_dir)
    trusted, wt = _PR_TREES[0], _PR_TREES[1]
    m_a, t_a, _pa = _tree_halves(a)
    m_b, t_b, _pb = _tree_halves(b)
    m_specs, t_specs = _pr_specs(specs)
    rc, names, err, norm, ign = 0, [], "", [], []
    if m_specs:
        rc, names, err, norm, ign = _tree_diff_one(wt, m_a, m_b, m_specs, rs, gpu, case, task_dir)
    if t_specs:
        if t_a is None or t_b is None:
            r2, n2, e2, o2, i2 = 1, [s for s in t_specs if not str(s).startswith(":(exclude")], "", [], []
        else:
            r2, n2, e2, o2, i2 = _tree_diff_one(trusted, t_a, t_b, t_specs, rs, gpu, case, task_dir)
        names, norm, ign = names + n2, norm + o2, ign + i2
        if rc not in (0, 1):
            pass
        elif r2 not in (0, 1):
            rc, err = r2, e2
        else:
            rc = 1 if (rc == 1 or r2 == 1) else 0
    return rc, names, err, norm, ign


def _tree_diff_one(
    repo_root: Path, a: str, b: str, specs: list[str], rs: str = "code",
    gpu: tuple[frozenset[str], str] | None = None,
    case: dict | None = None, task_dir: Path | None = None,
) -> tuple[int, list[str], str, list[str], list[str]]:
    """`git diff --raw a b -- specs` -> (rc, changed paths, error text, normalised paths, ignored paths).
    With `gpu` pins (`_gpu_pins`, GPU cases only) a non-engine path (`_gpu_ignored`) goes to the
    last element and never sets rc; a comment-only `Cargo.toml` / `rust-toolchain.toml` edit is normalised.
    A modified `.py` whose normalised AST, or `.rs` / C/C++ (`_CPP_EXTS`) whose
    comment-stripped text (unless `rs` is "raw" or the file is an include_str target), is identical on
    both sides is listed in the last element instead of the changed paths."""
    rc, out, err = _run_git_command(
        ["diff", "--raw", "-z", "--no-abbrev", "--no-renames", a, b, "--"] + specs, cwd=repo_root
    )
    if rc != 0:
        return rc, [], (err or out).strip(), [], []
    parts = out.split("\0")
    names: list[str] = []
    normalized: list[str] = []
    ignored: list[str] = []
    included: frozenset[str] | None = None
    included_known = True
    test_pin = _test_pin_checker(str(repo_root), a, b, case, task_dir) if case is not None else None
    i = 0
    while i + 1 < len(parts):
        meta, path = parts[i], parts[i + 1]
        i += 2
        if not meta.startswith(":"):
            continue
        if gpu is not None and _gpu_ignored(str(repo_root), a, b, path, gpu):
            ignored.append(path)
            continue
        if test_pin is not None and test_pin(path):
            ignored.append("test-only:" + path)
            continue
        fields = meta[1:].split()
        same = False
        if (
            len(fields) >= 5
            and fields[4] == "M"
            and fields[0] == fields[1]
            and fields[0] in ("100644", "100755")
        ):
            root = str(repo_root)
            if gpu is not None and posixpath.basename(path) in ("Cargo.toml", "rust-toolchain.toml"):
                na = _blob_norm(root, fields[2], "toml")
                nb = _blob_norm(root, fields[3], "toml")
                same = na is not None and na == nb
            elif path.endswith(".py"):
                na = _blob_norm(root, fields[2])
                nb = _blob_norm(root, fields[3])
                same = na is not None and na == nb
            elif (path.endswith(".rs") or path.endswith(_CPP_EXTS)) and rs != "raw":
                if included is None and included_known:
                    inc_a, inc_b = _rs_included(root, a), _rs_included(root, b)
                    included_known = inc_a is not None and inc_b is not None
                    included = (inc_a | inc_b) if included_known else frozenset()
                if included_known and path not in included:
                    if path.endswith(".rs"):
                        da, db = _blob_bytes(root, fields[2]), _blob_bytes(root, fields[3])
                        keep = rs == "docs" or any(
                            m in d for d in (da, db) if d is not None for m in _RS_DOC_MARKERS
                        )
                        kind = "rs_docs" if keep else "rs"
                    else:
                        kind = "cpp"
                    na = _blob_norm(root, fields[2], kind)
                    nb = _blob_norm(root, fields[3], kind)
                    same = na is not None and na == nb
        (normalized if same else names).append(path)
    return (1 if names else 0), names, "", normalized, ignored


def _scope_dirty(repo_root: Path, case: dict, testset: dict, tree: str, measured_only: bool = False) -> bool:
    """True when `tree` differs from HEAD on the case's pathspecs. `measured_only` (bound pr-review task): only the
    paths outside `.laiath/tasks/`, judged in the worktree (what a GPU sync snapshot would carry)."""
    if not tree:
        return False
    specs = _pathspecs(*_case_deps(case, testset))
    if measured_only and _pr_split(repo_root) is not None:
        m_specs, _t = _pr_specs(specs)
        if not m_specs:
            return False
        rc, _names, _err, _norm, _ign = _tree_diff_one(
            _PR_TREES[1], "HEAD", _tree_halves(tree)[0], m_specs, _case_rs_mode(case), _gpu_pins(case),
        )
        return rc != 0
    rc, _names, _err, _norm, _ign = _tree_diff(
        repo_root, "HEAD", tree, specs, rs=_case_rs_mode(case),
        gpu=_gpu_pins(case),
    )
    return rc != 0


def _worktree_dirty_outside_tasks(repo_root: Path) -> bool:
    """True when a tracked file outside `.laiath/tasks/` differs from HEAD (index or working tree); untracked files
    and dirty submodule contents do not count. A git error counts as dirty (snapshot sync, never a refused HEAD)."""
    rc, _o, _e = _run_git_command(
        ["diff", "--quiet", "--ignore-submodules=dirty", "HEAD", "--", ".", ":(exclude).laiath/tasks"], cwd=repo_root
    )
    return rc != 0


def _case_def_hash(case: dict) -> str:
    payload = json.dumps(
        {
            "pid": (case.get("provenance") or {}).get("pid"),
            "run": case.get("run"),
            "evidence_required": case.get("evidence_required"),
            "machine": case.get("machine"),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _driver_norm(rel: str, data: bytes) -> bytes:
    """Comment/whitespace-normalised driver bytes; anything not modelled compares raw."""
    suffix = Path(rel.lower()).suffix
    norm: bytes | None = None
    if suffix == ".py":
        norm = _py_norm(data)
    elif suffix == ".rs":
        norm = _rs_norm(data, True)
    elif suffix in (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"):
        norm = _cpp_norm(data)
    return b"r\0" + data if norm is None else b"n\0" + norm


_ARM_SEL_RE = re.compile(r"^\$(?:1|\{1(?::?[-=?][^}]*)?\})$")


def _bash_canon(text: str) -> list[str] | None:
    """`declare -f` body lines of the driver wrapped in a function (comments dropped, fixed layout); None on any failure."""
    bash = shutil.which("bash")
    if not bash:
        return None
    try:
        if subprocess.run([bash, "-n"], input=text.encode("utf-8"), capture_output=True, timeout=15).returncode != 0:
            return None
        p = subprocess.run([bash, "-c", 'eval "$(cat)"; declare -f __drv'],
                           input=("__drv() {\n" + text + "\n}").encode("utf-8"),
                           capture_output=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    lines = p.stdout.decode("utf-8", "replace").rstrip("\n").split("\n")
    if len(lines) < 3 or not lines[0].startswith("__drv ()") or lines[1].strip() != "{" or lines[-1] != "}":
        return None
    return lines[2:-1]


def _multiline_quote(lines: list[str], in_hd: list[bool]) -> bool:
    """True iff a quoted string spans lines on a canonical (comment-free) non-heredoc line."""
    for ln, hd in zip(lines, in_hd):
        if hd or re.search(r"<<(?!<)", ln):
            continue
        stripped = re.sub(r"\\.", "", ln)
        stripped = re.sub(r"'[^']*'", "", stripped)
        if stripped.count('"') % 2 or stripped.count("'") % 2:
            return True
    return False


def _driver_arm_split(rel: str, data: bytes, argvs: list[str] | None) -> tuple[str, list[str]] | None:
    """(shared text, selected arm texts) of a driver with top-level `case $1 in` statements; None = whole file."""
    if not argvs or not rel.lower().endswith(".sh"):
        return None
    text = data.decode("utf-8", "replace")
    if re.search(r"\$\{?0\b|BASH_SOURCE|\bshift\b|\bset\s+--", text) or Path(rel).name in text:
        return None
    lines = _bash_canon(text)
    if lines is None:
        return None
    n = len(lines)
    in_hd = [False] * n
    end = None
    for i, ln in enumerate(lines):
        if end is not None:
            in_hd[i] = True
            if ln.strip() == end:
                end = None
            continue
        m = re.search(r"<<(?!<)-?\s*([\"']?)(\w+)\1", ln)
        if m:
            end = m.group(2)
    if _multiline_quote(lines, in_hd):
        return None
    aliases = set()
    for ln in lines:
        m = re.match(r"^    ([A-Za-z_]\w*)=(.*?);?\s*$", ln)
        if m and _ARM_SEL_RE.match(m.group(2).strip("\"'")):
            if sum(1 for x in lines if re.search(rf"\b{m.group(1)}=", x)) == 1:
                aliases.add(m.group(1))
    stmts: list[list[tuple[list[str], int, int]]] = []
    i = 0
    while i < n:
        m = None if in_hd[i] else re.match(r"^    case (.+) in\s*$", lines[i])
        sel = m.group(1).strip().strip("\"'") if m else ""
        if not (m and (_ARM_SEL_RE.match(sel) or (sel.startswith("$") and sel[1:].strip("{}") in aliases))):
            i += 1
            continue
        k = next((x for x in range(i + 1, n) if not in_hd[x] and lines[x].rstrip(";") == "    esac"), None)
        if k is None:
            return None
        if any(not in_hd[x] and lines[x].strip() in (";&", ";;&") for x in range(i + 1, k)):
            return None
        heads = [x for x in range(i + 1, k) if not in_hd[x] and re.match(r"^ {8}(?! )\S.*\)\s*$", lines[x])]
        arms = []
        for h, nxt in zip(heads, heads[1:] + [k]):
            pats = [q.strip() for q in lines[h].strip()[:-1].split("|")]
            pats = [q[1:-1] if len(q) > 1 and q[0] == q[-1] and q[0] in "\"'" else q for q in pats]
            if any(re.search(r"[$`\"'\\\[]|[?*+@!]\(", q) or (q != "*" and re.search(r"[?*]", q)) for q in pats):
                return None
            arms.append((pats, h + 1, nxt))
        stmts.append(arms)
        i = k + 1
    if not stmts:
        return None
    body: set[int] = set()
    picked: list[str] = []
    for arms in stmts:
        chosen = set()
        for arg in argvs:
            for idx, (pats, _a, _b) in enumerate(arms):
                if any(fnmatch.fnmatchcase(arg, q) for q in pats):
                    chosen.add(idx)
                    break
        for idx, (_p, a0, b0) in enumerate(arms):
            body.update(range(a0, b0))
            if idx in chosen:
                picked.append("\n".join(lines[a0:b0]))
    shared = "\n".join(ln for x, ln in enumerate(lines) if x not in body)
    return shared, picked


def _driver_unit_text(rel: str, data: bytes, argvs: list[str] | None) -> bytes:
    """Hash text of one driver: shared text + the case-selected arm of every top-level `case $1 in`
    statement; the whole-file text (`_driver_norm`, byte-identical to the legacy hash) on every fallback."""
    split = _driver_arm_split(rel, data, argvs)
    if split is None:
        return _driver_norm(rel, data)
    return b"a\0" + split[0].encode("utf-8") + b"\0" + "\0".join(split[1]).encode("utf-8")


def _driver_invocations(cmd: str, name: str) -> list[str] | None:
    """First literal argument of every `... <name> <arg>` invocation in `cmd`; None = not narrowable."""
    from validation_lint import _SCRIPT_REF_RE
    if not any(r.split("/")[-1] == name for r in _SCRIPT_REF_RE.findall(cmd)):
        return None
    args: list[str] = []
    for seg in re.split(r"&&|\|\||[;|\n]", cmd):
        try:
            toks = shlex.split(seg)
        except ValueError:
            toks = seg.split()
        for j, t in enumerate(toks):
            if t.split("/")[-1] == name:
                a = toks[j + 1] if j + 1 < len(toks) else ""
                if not a or re.search(r"[$`]", a):
                    return None
                args.append(a)
    return args or None


def _driver_narrow(path: Path, data: bytes, cmds: list[str]) -> str | None:
    """Reference-discovery text of a cmd-named dispatcher: its non-arm text + the arms its cmds select; None = whole file."""
    argvs: list[str] = []
    for cmd in cmds:
        inv = _driver_invocations(cmd, path.name)
        if inv is None:
            return None
        argvs.extend(inv)
    split = _driver_arm_split(path.name, data, argvs)
    return None if split is None else split[0] + "\n" + "\n".join(split[1])


def _driver_files(case: dict, task_dir: Path) -> dict[str, tuple[bytes, list[str] | None]]:
    """{task-dir-relative path: (bytes, literal first args or None = hash the whole file)} of the per-case driver key
    (`validation_lint._case_key_files`: `drivers:`, or arm-narrowed reference discovery, or the whole scenarios tree)."""
    from validation_lint import _SCRIPT_REF_RE, _case_key_files
    root = task_dir.resolve()
    paths, _why = _case_key_files(case, task_dir, _driver_narrow)
    cmds = [c for _kp, c in _case_cmds(case)]
    files: dict[str, bytes] = {}
    args: dict[str, list[str]] = {}
    whole: set[str] = set()
    for p in paths:
        try:
            rel = p.relative_to(root).as_posix()
            files[rel] = p.read_bytes()
        except (ValueError, OSError):
            continue
        naming = [c for c in cmds if any(r.split("/")[-1] == p.name for r in _SCRIPT_REF_RE.findall(c))]
        if not naming:
            whole.add(rel)
        for c in naming:
            inv = _driver_invocations(c, p.name)
            if inv is None:
                whole.add(rel)
            else:
                args.setdefault(rel, []).extend(inv)
    for rel in files:
        for other, odata in files.items():
            refs = {r.split("/")[-1] for r in _SCRIPT_REF_RE.findall(odata.decode("utf-8", "replace"))}
            if other != rel and Path(rel).name in refs:
                whole.add(rel)
    return {rel: (data, None if rel in whole else args.get(rel)) for rel, data in files.items()}


def _driver_files_legacy(case: dict, task_dir: Path) -> dict[str, tuple[bytes, list[str] | None]]:
    """Pre-per-case-key file set (every script reachable from the cmds by a 3-level closure); compat map source only."""
    from validation_lint import _SCRIPT_REF_RE
    root = task_dir.resolve()
    files: dict[str, bytes] = {}
    args: dict[str, list[str]] = {}
    whole: set[str] = set()
    for _kp, cmd in _case_cmds(case):
        paths: list[Path] = []
        _driver_texts(cmd, task_dir, paths)
        for p in paths:
            try:
                rel = p.resolve().relative_to(root).as_posix()
                files[rel] = p.read_bytes()
            except (ValueError, OSError):
                continue
            inv = _driver_invocations(cmd, p.name)
            if inv is None:
                whole.add(rel)
            else:
                args.setdefault(rel, []).extend(inv)
    for rel in files:
        for other, odata in files.items():
            refs = {r.split("/")[-1] for r in _SCRIPT_REF_RE.findall(odata.decode("utf-8", "replace"))}
            if other != rel and Path(rel).name in refs:
                whole.add(rel)
    return {rel: (data, None if rel in whole else args.get(rel)) for rel, data in files.items()}


def _files_hash(files: dict[str, tuple[bytes, list[str] | None]], legacy: bool = False) -> str | None:
    if not files:
        return None
    h = hashlib.sha256()
    for rel in sorted(files):
        data, argvs = files[rel]
        unit = _driver_norm(rel, data) if legacy else _driver_unit_text(rel, data, argvs)
        h.update(rel.encode("utf-8") + b"\0" + unit + b"\0")
    return h.hexdigest()


def _driver_hash(case: dict, task_dir: Path) -> str | None:
    """sha256 over the task-dir scripts a case cmd names (gitignored, so absent from the tree key)."""
    return _files_hash(_driver_files(case, task_dir))


def _driver_pair(case: dict, task_dir: Path) -> tuple[frozenset, str | None]:
    """(hashes that map to the current key, current hash). A hash of an older file set (legacy closure, arm-unit or
    whole-file domain; the case without `drivers:`) maps only when the current key's files are a subset of that set:
    a stored hash cannot vouch for a file it never hashed."""
    files = _driver_files(case, task_dir)
    keyset = set(files)
    srcs: list[dict] = []
    legacy = _driver_files_legacy(case, task_dir)
    if keyset <= set(legacy):
        srcs.append(legacy)
    if case.get("drivers"):
        auto = _driver_files({k: v for k, v in case.items() if k != "drivers"}, task_dir)
        if keyset <= set(auto):
            srcs.append(auto)
    mapped = {h for f in srcs for h in (_files_hash(f), _files_hash(f, legacy=True))}
    mapped.discard(None)
    return frozenset(mapped), _files_hash(files)


def _drivers_norm(h: str | None, case: dict, task_dir: Path, pair=None) -> str | None:
    """`h` mapped to the current-key domain: a mapped older-set hash of the current files becomes the current hash."""
    mapped, new = pair or _driver_pair(case, task_dir)
    return new if h is not None and h in mapped else h


def _drivers_differ(stored: str | None, cur: str | None, case: dict, task_dir: Path) -> bool:
    """Symmetric: a mapped older-set hash equals the current hash; an edited file differs from both."""
    if stored == cur:
        return False
    pair = _driver_pair(case, task_dir)
    return _drivers_norm(stored, case, task_dir, pair) != _drivers_norm(cur, case, task_dir, pair)


SNAPSHOT_DIR = "driver-snapshots"


def _snapshot_drivers(case: dict, task_dir: Path, h: str | None) -> None:
    """Copy the case's driver files to <task>/driver-snapshots/<h[:12]>/ once, only when they hash to `h`."""
    if not h:
        return
    dest = task_dir / SNAPSHOT_DIR / h[:12]
    if dest.exists():
        return
    files = _driver_files(case, task_dir)
    if _files_hash(files) != h:
        return
    tmp = task_dir / SNAPSHOT_DIR / f".tmp-{h[:12]}-{os.getpid()}"
    try:
        shutil.rmtree(tmp, ignore_errors=True)
        for rel, (data, _argvs) in files.items():
            f = tmp / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        os.replace(tmp, dest)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)


def _case_key(case: dict, task_dir: Path) -> dict:
    """The untracked parts of a case's content key: its definition hash and driver hash."""
    return {"def_hash": _case_def_hash(case), "drivers": _driver_hash(case, task_dir)}


def _read_keys(task_dir: Path) -> dict:
    try:
        data = json.loads((task_dir / KEYS_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    cases = data.get("cases") if isinstance(data, dict) else None
    return cases if isinstance(cases, dict) else {}


def _promoted_key(task_dir: Path, case: dict, committed_runs: list[dict]) -> dict | None:
    """The promoted {def_hash, drivers} of a case (a missing part = unknown); None when the case has no committed record."""
    cid = case.get("id")
    mine = [r for r in committed_runs if r.get("case") == cid and not r.get("at_base")]
    if not mine:
        return None
    entry = _read_keys(task_dir).get(cid)
    if isinstance(entry, dict):
        return {k: entry[k] for k in ("def_hash", "drivers") if k in entry}
    newest = max(mine, key=_run_ts_key)
    out: dict = {}
    if newest.get("def_hash"):
        out["def_hash"] = newest["def_hash"]
    if "drivers" in newest:
        out["drivers"] = newest["drivers"]
    return out


def _key_edits(case: dict, task_dir: Path, promoted: dict | None) -> list[str]:
    """Subset of ["driver", "def"]: the case's current part differs from its promoted part."""
    if promoted is None:
        return []
    cur = _case_key(case, task_dir)
    out = []
    if "drivers" in promoted and _drivers_differ(promoted["drivers"], cur["drivers"], case, task_dir):
        out.append("driver")
    if "def_hash" in promoted and promoted["def_hash"] != cur["def_hash"]:
        out.append("def")
    return out


def _driver_accepts(task_dir: Path) -> dict[str, dict]:
    """Last `driver:<id>` record per case id in testset-integrity.jsonl (file order, last wins)."""
    out: dict[str, dict] = {}
    for a in _read_runs(task_dir, INTEGRITY_FILE):
        k = str(a.get("key", ""))
        if k.startswith("driver:"):
            out[k.split(":", 1)[1]] = a
    return out


def _carry(case: dict, entry: dict, latest: dict, want: dict, task_dir: Path, driver_accepts: dict) -> dict | None:
    """The `driver` stale reason is dropped when the newest driver:<id> accept states path_unchanged for this PASS."""
    if is_tier0(entry) or not _heavy_case(entry) or latest.get("outcome") != "PASS":
        return None
    if "drivers" not in latest or "drivers" not in want:
        return None
    acc = driver_accepts.get(case.get("id"))
    pu = acc.get("path_unchanged") if acc else None
    if not isinstance(pu, dict) or acc.get("sha") != pu.get("to"):
        return None
    if _drivers_differ(pu.get("from"), latest["drivers"], case, task_dir):
        return None
    if _drivers_differ(pu.get("to"), want["drivers"], case, task_dir):
        return None
    return {"run_at": pu.get("run_at"), "from": pu.get("from"), "to": pu.get("to"), "accept_ts": acc.get("ts")}


def _dep_carry(case: dict, entry: dict, latest: dict, ref: str, changed: list[str], repo_root: Path,
               task_dir: Path, driver_accepts: dict) -> dict | None:
    """The `code` stale reason is dropped when only `driver_carry.paths` changed since this heavy PASS and the newest
    driver:<id> accept is a `driver-deps` carry of this PASS whose reviewed content equals the current content."""
    dc = case.get("driver_carry")
    paths = [p for p in (dc.get("paths") or []) if isinstance(p, str)] if isinstance(dc, dict) else []
    if not paths or not changed or any(c not in paths for c in changed):
        return None
    if is_tier0(entry) or not _heavy_case(entry) or latest.get("outcome") != "PASS" or not latest.get("tree"):
        return None
    acc = driver_accepts.get(case.get("id"))
    pu = acc.get("path_unchanged") if acc else None
    if not isinstance(pu, dict) or pu.get("kind") != "driver-deps" or not pu.get("dep_tree"):
        return None
    proof = pu.get("proof")
    if pu.get("tree_from") != latest.get("tree") or not isinstance(proof, dict) or proof.get("rc") != 0:
        return None
    if _tree_diff(repo_root, pu["dep_tree"], ref, _pathspecs(paths, []))[0] != 0:
        return None
    return {"run_at": pu.get("run_at"), "from": pu.get("from"), "to": pu.get("to"), "accept_ts": acc.get("ts"),
            "kind": "driver-deps", "paths": changed}


def _pending_reasons(
    repo_root: Path, task_dir: Path, case: dict, testset: dict, tree: str, committed_runs: list[dict],
) -> list[str]:
    """Why a run of `case` now is not committed: subset of ["code", "driver", "def"], in that order."""
    reasons = ["code"] if _scope_dirty(repo_root, case, testset, tree) else []
    return reasons + _key_edits(case, task_dir, _promoted_key(task_dir, case, committed_runs))


# =============================================================================
# Command: stamp
# =============================================================================

def _compute_stamp(
    repo_root: Path, deps: list[str], deps_exclude: list[str], testset: object = None,
    task_dir: Path | None = None,
) -> dict | None:
    """Build the stamp dict for the current HEAD, or None if HEAD is unresolvable."""
    rc, head_out, _ = _run_git_command(["rev-parse", "HEAD"], cwd=_measure_root(repo_root))
    if rc != 0:
        return None
    _note_abs_deps(testset)
    return {
        "commit": head_out.strip(),
        "fingerprint": _diff_fingerprint(repo_root, deps, deps_exclude),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def cmd_stamp(args: argparse.Namespace) -> int:
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return 1

    deps, deps_exclude = _load_deps(task_dir)
    testset = _load_testset(task_dir) or {}
    stamp = _compute_stamp(repo_root, deps, deps_exclude, testset, task_dir)
    if stamp is None:
        print("validation_status: git rev-parse HEAD failed", file=sys.stderr)
        return 1
    # Case-scoped fingerprints captured NOW (stamp time), for `append` --
    # computing them at append time would miss edits made after the stamp.
    if tree := _snapshot(repo_root, _all_specs(testset)):
        stamp["tree"] = tree
    case_fps = {
        c["id"]: fp for c in testset.get("cases") or []
        if c.get("id") and (fp := _case_fingerprint(repo_root, c, testset))
    }
    if case_fps:
        stamp["case_fingerprints"] = case_fps

    (task_dir / STAMP_FILE).write_text(
        json.dumps(stamp, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(stamp, ensure_ascii=False))
    return 0


def _ensure_stamp(task_dir: Path, repo_root: Path, testset: dict) -> dict:
    """Return a stamp for the tree `run` is about to execute, persisting it.

    Always recomputed (not only when HEAD moved): `run` dispatches now, so the
    commit AND the deps-scoped working-tree fingerprint must describe the
    current tree. Reusing an older same-HEAD stamp would record a stale
    fingerprint and `build` would mark the fresh run stale immediately.
    Unresolvable HEAD → {} (empty commit → `build` marks the run stale)."""
    deps = testset.get("deps") or []
    deps_exclude = testset.get("deps_exclude") or []
    computed = _compute_stamp(repo_root, deps, deps_exclude, testset, task_dir)
    if computed is None:
        return {}
    if tree := _snapshot(repo_root, _all_specs(testset)):
        computed["tree"] = tree
    stamp_path = _stamp_path(task_dir)
    # Carry over the gpu probe cache (L8: "cached once per commit") — it's
    # keyed by commit per-machine, so a probe cached for the current HEAD
    # survives across `run`'s own re-stamping.
    if stamp_path.is_file():
        try:
            prev = json.loads(stamp_path.read_text(encoding="utf-8"))
            if prev.get("probe"):
                computed["probe"] = prev["probe"]
        except (OSError, json.JSONDecodeError):
            pass
    stamp_path.write_text(
        json.dumps(computed, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return computed


# =============================================================================
# Command: append
# =============================================================================

def cmd_append(args: argparse.Namespace) -> int:
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return 1

    raw = args.record
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        record_path = _resolve_task_dir(raw, repo_root)
        if not record_path.is_file():
            print(
                "validation_status: <run-record> is neither valid JSON nor an existing file",
                file=sys.stderr,
            )
            return 1
        record = json.loads(record_path.read_text(encoding="utf-8"))

    if "case" not in record or "outcome" not in record:
        print(
            "validation_status: run record must have at least 'case' and 'outcome'",
            file=sys.stderr,
        )
        return 1

    if record["outcome"] not in ACCEPTED_OUTCOMES:
        print(
            f"validation_status: outcome must be one of {sorted(ACCEPTED_OUTCOMES)}, "
            f"got {record['outcome']!r}",
            file=sys.stderr,
        )
        return 1

    if record["outcome"] == "FAIL" and record.get("log"):
        # R8/R9: a manual FAIL whose readable log ends in an INFRA line is infrastructure.
        for lp in (Path(str(record["log"])), task_dir / str(record["log"]), repo_root / str(record["log"])):
            try:
                if lp.is_file():
                    infra = _infra_reason(lp.read_text(encoding="utf-8", errors="replace"))
                    if infra:
                        record["outcome"] = "INCONCLUSIVE"
                        record["inconclusive_reason"] = infra
                    break
            except OSError:
                pass

    stamp_path = task_dir / STAMP_FILE
    stamp = (
        json.loads(stamp_path.read_text(encoding="utf-8")) if stamp_path.is_file() else {}
    )
    record["writer"] = "append"  # only `run` writes "run"; a given value is overwritten
    record.setdefault("commit", stamp.get("commit", ""))
    record.setdefault("fingerprint", stamp.get("fingerprint", ""))
    if stamp.get("tree"):
        record.setdefault("tree", stamp["tree"])
    record.setdefault("timestamp", datetime.now(timezone.utc).isoformat())

    testset = _load_testset(task_dir)
    route_case: dict | None = None
    if testset:
        for case in testset.get("cases") or []:
            if case.get("id") == record["case"]:
                route_case = case
                record.setdefault("tier", _case_tier(case))
                record.setdefault("def_hash", _case_def_hash(case))
                record.setdefault("drivers", _driver_hash(case, task_dir))
                case_fp = (stamp.get("case_fingerprints") or {}).get(case.get("id"))
                if case_fp and record["fingerprint"] == stamp.get("fingerprint", ""):
                    record["fingerprint"] = case_fp
                bucket, _slug = _classify_pid((case.get("provenance") or {}).get("pid", ""))
                case_machine = _resolve_machine(case, bucket)
                case_cmd = (case.get("run") or {}).get("cmd") or ""
                # D3 (locked): checked first — a manually-appended PASS for a
                # machine:gpu cargo-test case with no positive-match evidence
                # is always suspect, regardless of whether an 'evidence' map
                # was also supplied.
                if (
                    record["outcome"] == "PASS"
                    and case_machine == "gpu"
                    and "cargo test" in case_cmd
                    and not _has_positive_gpu_evidence(case)
                ):
                    record["outcome"] = "INCONCLUSIVE"
                    record["inconclusive_reason"] = "no-positive-evidence"
                    print(
                        f"validation_status: case {record['case']} is machine:gpu cargo test "
                        "with no positive-match evidence_required pattern; downgraded PASS -> "
                        "INCONCLUSIVE(no-positive-evidence)",
                        file=sys.stderr,
                    )
                if (
                    record["outcome"] == "PASS"
                    and case.get("evidence_required")
                    and not record.get("evidence")
                ):
                    record["outcome"] = "INCONCLUSIVE"
                    print(
                        f"validation_status: case {record['case']} has evidence_required "
                        "but no 'evidence' map in the run record; downgraded PASS -> "
                        "INCONCLUSIVE",
                        file=sys.stderr,
                    )
                if (
                    record["outcome"] == "PASS"
                    and case_machine == "gpu"
                    and not record.get("device")
                ):
                    record["outcome"] = "INCONCLUSIVE"
                    record["inconclusive_reason"] = "gpu-unverified"
                    print(
                        f"validation_status: case {record['case']} is machine:gpu but the run "
                        "record has no 'device'; downgraded PASS -> INCONCLUSIVE(gpu-unverified)",
                        file=sys.stderr,
                    )
                break

    reasons = (
        _pending_reasons(repo_root, task_dir, route_case, testset, record.get("tree", ""), _read_runs(task_dir))
        if route_case and not record.get("at_base") else []
    )
    pending = bool(reasons)
    if pending and not record.get("tree"):
        print("validation_status: could not snapshot the working tree", file=sys.stderr)
        return 1
    if pending:
        record["pending_reason"] = reasons
    runs_path = task_dir / (PENDING_FILE if pending else RUNS_FILE)
    with runs_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if route_case is not None:
        _snapshot_drivers(route_case, task_dir, record.get("drivers"))
    if pending:
        # The scratch view is judged against the working tree as it is NOW.
        _write_verify_status(
            task_dir, repo_root, testset, _snapshot(repo_root, _all_specs(testset)) or record.get("tree", "")
        )
        # The committed view too: key_edits / gate_ready reach the on-disk status (RT-01).
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_build(args)
    elif testset:
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_build(args)

    print(
        f"Appended run record for case {record['case']} ({record['outcome']}) -> {runs_path}"
        + (" (uncommitted: pending)" if pending else "")
        + (f" reason={','.join(reasons)}" if pending else "")
    )
    return 0


# =============================================================================
# Command: build
# =============================================================================

def _read_runs(task_dir: Path, name: str = RUNS_FILE) -> list[dict]:
    p = task_dir / name
    if not p.is_file():
        return []
    runs = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return runs


def _latest_runs_per_case(runs: list[dict]) -> dict[str, list[dict]]:
    by_case: dict[str, list[dict]] = {}
    for r in runs:
        by_case.setdefault(r.get("case", ""), []).append(r)
    return by_case


def _same_run_key(r: dict, latest: dict, same_tree=None) -> bool:
    """True iff run `r` is keyed like `latest`: same def_hash and drivers, and the
    same tree (sha equal, else `same_tree(a, b)`); legacy records compare
    (commit, fingerprint)."""
    if r.get("def_hash") != latest.get("def_hash") or r.get("drivers") != latest.get("drivers"):
        return False
    if latest.get("tree") or r.get("tree"):
        a, b = r.get("tree"), latest.get("tree")
        return bool(a and b) and (a == b or bool(same_tree and same_tree(a, b)))
    return all(r.get(k) == latest.get(k) for k in ("commit", "fingerprint"))


def _same_key_fail(case_runs: list[dict], same_tree=None) -> bool:
    """R21: True iff a FAIL record exists on the latest run's key -- instability on
    unchanged code. INCONCLUSIVE does not count (an environment problem, not case
    instability); other keys never count: FAIL@A, PASS@B, PASS@A (a reverted fix)
    is still a flip on A."""
    if not case_runs:
        return False
    latest = case_runs[-1]
    memo: dict = {}

    def tree_eq(a, b):
        if a not in memo:
            memo[a] = bool(same_tree and same_tree(a, b))
        return memo[a]

    return any(
        r.get("outcome") == "FAIL" and _same_run_key(r, latest, tree_eq)
        for r in case_runs
    )


def _never_ran_view(r: dict, task_dir: Path, repo_root: Path) -> dict:
    """HG-018 read-time view: a stored FAIL whose readable log shows the case's driver was
    never executed is seen as INCONCLUSIVE (never-ran), so it sets no fail flag. The record
    file is not changed; no readable log pointer leaves the record as it is."""
    if r.get("outcome") != "FAIL" or r.get("exit_code") != 2:
        return r
    lp = _ml_log_path(task_dir, repo_root, r.get("artifact") or r.get("log"))
    if lp is None and isinstance(r.get("artifact"), str):
        cand = task_dir / RUNS_DIR / re.split(r"[\\/]", r["artifact"])[-1]
        lp = cand if cand.is_file() else None
    if lp is None:
        return r
    try:
        text = lp.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return r
    reason = _never_ran_reason(text, r.get("exit_code"))
    return {**r, "outcome": "INCONCLUSIVE", "inconclusive_reason": reason} if reason else r


def _fail_flags(case_runs: list[dict], same_tree=None, run_once: bool = False) -> tuple[bool, bool]:
    """(fail_final, fail_confirmed) on the latest run's key. fail_final: the latest
    record is a FAIL (no automatic path re-runs it). fail_confirmed: K also holds an
    earlier PASS or FAIL (PASS then FAIL, or a FAIL already re-run once) -- no further
    run without --force. Own-deps changes are covered by content keying (stale); the
    `after:` prerequisite reset is applied by the caller."""
    if not case_runs or case_runs[-1].get("outcome") != "FAIL":
        return False, False
    if run_once:  # HG-037: a heavy case's first FAIL is final on this key
        return True, True
    latest = case_runs[-1]
    memo: dict = {}

    def tree_eq(a, b):
        if a not in memo:
            memo[a] = bool(same_tree and same_tree(a, b))
        return memo[a]

    confirmed = any(
        r.get("outcome") in ("PASS", "FAIL") and _same_run_key(r, latest, tree_eq)
        for r in case_runs[:-1]
    )
    return True, confirmed


# =============================================================================
# Model-limit disposition (plan.md 13.1 A1-A4, 13.4 A15): derived only from machine-written logs
# =============================================================================

ORACLE_RUNS_FILE = "oracle-runs.jsonl"
ORACLE_CAP_MIN = 60.0  # basis: an HF oracle pass over a 2c MCQ set; `oracle-run --cap-min` overrides
_ML_PREFIX = "model-limit:"
_ML_ROW_RE = re.compile(r"^\s*MCQ-ROW q=(\S+) pred=(\S+) gold=(\S+) finish=(\S+) marker=(\S+)\s*$", re.M)
_ML_SUM_RE = re.compile(r"^\s*MCQ-SUMMARY correct=(\d+) total=(\d+) n_error=(\d+) f1_samples=(\d+)\s*$", re.M)
_ML_PROV_RE = re.compile(r"^\s*ORACLE-PROVENANCE model_id=(\S+) prompt_source=(\S+) proxy=(\S+)\s*$", re.M)


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _ml_log_path(task_dir: Path, repo_root: Path, ref: object) -> Path | None:
    """The file a record's `artifact` / `log` field names (absolute, task-relative or repo-relative)."""
    if not isinstance(ref, str) or not ref:
        return None
    p = Path(ref)
    for cand in ([p] if p.is_absolute() else [task_dir / p, repo_root / p]):
        if cand.is_file():
            return cand
    return None


def _ml_eligible(case: dict) -> dict | None:
    """A1: the `model_limit:` block of a case, only when complete (an empty `{}` block is never eligible)."""
    blk = case.get("model_limit")
    if not isinstance(blk, dict):
        return None
    oracle = blk.get("oracle")
    floor = blk.get("floor")
    if not (isinstance(blk.get("parity_case"), str) and blk["parity_case"].strip()
            and isinstance(floor, int) and not isinstance(floor, bool)
            and isinstance(oracle, dict)
            and isinstance(oracle.get("cmd"), str) and oracle["cmd"].strip()
            and isinstance(oracle.get("model_id"), str) and oracle["model_id"].strip()):
        return None
    return blk


def _ml_parse(text: str) -> dict:
    """The MCQ lines of a log: rows {q: (pred, gold, finish, marker)}, row count, summary, provenance."""
    rows_l = _ML_ROW_RE.findall(text)
    sm = _ML_SUM_RE.findall(text)
    pv = _ML_PROV_RE.findall(text)
    return {
        "rows": {r[0]: r[1:] for r in rows_l}, "n_rows": len(rows_l),
        "summary": tuple(int(x) for x in sm[-1]) if sm else None,  # (correct, total, n_error, f1_samples)
        "prov": pv[-1] if pv else None,  # (model_id, prompt_source, proxy)
    }


def _ml_rows_complete(parsed: dict, total: int | None) -> bool:
    return total is not None and parsed["n_rows"] == total and len(parsed["rows"]) == total


def _ml_score_only(parsed: dict, floor: int) -> str | None:
    """A2: the first failed score-only check name, or None."""
    correct, _total, n_error, f1_samples = parsed["summary"]
    if n_error != 0:
        return "n_error"
    rows = parsed["rows"].values()
    if any(r[0] not in ("A", "B", "C", "D") for r in rows):
        return "pred"
    if any(r[2] != "stop" for r in rows):
        return "finish"
    if any(r[3] != "0" for r in rows):
        return "marker"
    if f1_samples < 80:
        return "f1_samples"
    if correct >= floor:
        return "floor"
    return None


def _ml_accept_records(task_dir: Path) -> dict[str, dict]:
    """case id -> latest `model-limit:<id>` integrity record."""
    return {str(r["key"])[len(_ML_PREFIX):]: r for r in _read_runs(task_dir, INTEGRITY_FILE)
            if str(r.get("key", "")).startswith(_ML_PREFIX)}


def _ml_hold(task_dir: Path, repo_root: Path, case: dict, case_runs: list[dict], entries: dict,
             acc: dict | None) -> dict | None:
    """A3 / A15: `cases[id].model_limit` = {evidence, run_ts, parity_case} while the accept still holds, else None.
    Holds on the accepted FAIL record itself; carries to a newer FAIL record only when that record is `run`-written,
    score-only, has identical preds, and `parity_case` is a fresh PASS in the same view. Any other newer record voids it."""
    blk = _ml_eligible(case)
    if blk is None or acc is None or not case_runs:
        return None
    latest = case_runs[-1]
    if latest.get("outcome") != "FAIL" or latest.get("writer") != "run":
        return None
    ev_path = _ml_log_path(task_dir, repo_root, acc.get("evidence"))
    if ev_path is None or _file_sha256(ev_path) != acc.get("sha"):
        return None
    latest_log = _ml_log_path(task_dir, repo_root, latest.get("artifact"))
    if latest_log is None or _file_sha256(latest_log) != latest.get("log_sha256"):
        return None
    out = {"evidence": acc.get("evidence"), "run_ts": acc.get("run_ts"), "parity_case": blk["parity_case"]}
    if latest.get("timestamp") == acc.get("run_ts"):
        return out if latest.get("log_sha256") == acc.get("fail_log_sha") else None
    # carry-over to a newer FAIL record
    accepted = next((r for r in case_runs if r.get("timestamp") == acc.get("run_ts")), None)
    if accepted is None:
        return None
    acc_log = _ml_log_path(task_dir, repo_root, accepted.get("artifact"))
    if acc_log is None or _file_sha256(acc_log) != acc.get("fail_log_sha"):
        return None  # A15: the accepted FAIL log was edited after the accept
    new_p, old_p = _ml_parse(latest_log.read_text(encoding="utf-8", errors="replace")), \
        _ml_parse(acc_log.read_text(encoding="utf-8", errors="replace"))
    if new_p["summary"] is None or not _ml_rows_complete(new_p, new_p["summary"][1]):
        return None
    if _ml_score_only(new_p, blk["floor"]) is not None or new_p["rows"].keys() != old_p["rows"].keys():
        return None
    if any(new_p["rows"][q][0] != old_p["rows"][q][0] for q in new_p["rows"]):
        return None
    par = entries.get(blk["parity_case"]) or {}
    if par.get("state") != "fresh" or par.get("last_outcome") != "PASS":
        return None
    return out


def _ml_by_case(task_dir: Path, repo_root: Path, testset: object) -> dict[str, list[dict]]:
    """Latest-first view of the records the HEAD status judges (committed + credited pending), per case."""
    runs = [r for r in _read_runs(task_dir) if not r.get("at_base")]
    extra = [{**r, "pending": True} for r in _valid_pending(task_dir, repo_root, testset, "HEAD", key="promoted")
             if not r.get("at_base")]
    return _latest_runs_per_case(sorted(runs + extra, key=_run_ts_key))


def _ml_status_entry(status: dict, cid: str) -> dict | None:
    for slugs in status["taxonomy"].values():
        for entries in slugs.values():
            for e in entries:
                if e.get("id") == cid:
                    return e
    return None


def _ml_oracle_row(task_dir: Path, cid: str) -> dict | None:
    rows = [r for r in _read_runs(task_dir, ORACLE_RUNS_FILE) if r.get("case") == cid]
    return rows[-1] if rows else None


def _ml_validate(task_dir: Path, repo_root: Path, testset: object, cid: str,
                 evidence_arg: str | None) -> tuple[dict | None, str | None]:
    """A2 validator. -> (integrity fields incl. `sha`, None) or (None, "<ML-ID>[ <detail>]")."""
    cases = [c for c in ((testset or {}).get("cases") or []) if isinstance(c, dict)] if isinstance(testset, dict) else []
    case = next((c for c in cases if c.get("id") == cid), None)
    blk = _ml_eligible(case) if case is not None else None
    if blk is None:
        return None, "ML-NOT-ELIGIBLE"
    status = _compute_status(task_dir, repo_root, testset)
    entry = _ml_status_entry(status, cid)
    by_case = _ml_by_case(task_dir, repo_root, testset)
    runs = by_case.get(cid) or []
    if (entry is None or entry.get("state") != "fresh" or not entry.get("fail_final") or not runs
            or runs[-1].get("outcome") != "FAIL"):
        return None, "ML-NOT-FAIL-FINAL"
    fail = runs[-1]
    if fail.get("writer") != "run":
        return None, "ML-NOT-RUN-RECORD"
    fail_log = _ml_log_path(task_dir, repo_root, fail.get("artifact"))
    fail_sha = _file_sha256(fail_log) if fail_log is not None else None
    if fail_sha is None or fail_sha != fail.get("log_sha256"):
        return None, "ML-LOG-EDITED fail-log"
    orow = _ml_oracle_row(task_dir, cid)
    ev_path = _ml_log_path(task_dir, repo_root, evidence_arg)
    row_path = _ml_log_path(task_dir, repo_root, orow.get("log")) if orow else None
    if orow is None or ev_path is None or row_path is None or ev_path.resolve() != row_path.resolve():
        return None, "ML-EVIDENCE-MISMATCH"
    ev_sha = _file_sha256(row_path)
    if ev_sha is None or ev_sha != orow.get("log_sha256"):
        return None, "ML-LOG-EDITED oracle-log"
    fp = _ml_parse(fail_log.read_text(encoding="utf-8", errors="replace"))
    op = _ml_parse(row_path.read_text(encoding="utf-8", errors="replace"))
    total = fp["summary"][1] if fp["summary"] else None
    if not _ml_rows_complete(fp, total):
        return None, "ML-ROWS-INCOMPLETE fail-log"
    if not _ml_rows_complete(op, total) or op["prov"] is None:
        return None, "ML-ROWS-INCOMPLETE oracle-log"
    bad = _ml_score_only(fp, blk["floor"])
    if bad:
        return None, f"ML-NOT-SCORE-ONLY {bad}"
    model_id, prompt_source, proxy = op["prov"]
    if (model_id != blk["oracle"]["model_id"] or prompt_source != "hf-chat-template" or proxy != "0"
            or orow.get("rc") != 0):
        return None, "ML-ORACLE-PROVENANCE"
    for q in sorted(fp["rows"]):
        if q not in op["rows"] or op["rows"][q][0] != fp["rows"][q][0]:
            return None, f"ML-PARITY-MISMATCH {q}"
    par = by_case.get(blk["parity_case"]) or []
    if not par or par[-1].get("outcome") != "PASS" or par[-1].get("commit") != fail.get("commit"):
        return None, "ML-NO-2B-PASS"
    par_case = next((c for c in cases if c.get("id") == blk["parity_case"]), None)
    if par_case is None or par_case.get("proxy") is True:
        return None, "ML-2B-PROXY"
    return {
        "sha": ev_sha, "fail_log_sha": fail_sha, "run_ts": fail.get("timestamp"), "oracle_ts": orow.get("ts"),
        "evidence": orow.get("log"),
    }, None


def status_now(task_dir: Path, ref: str = "HEAD") -> dict | None:
    """Public loader (WP3, WP2b): the status recomputed now, never read from validation-status.json; None when the
    task has no testset."""
    testset = _load_testset(Path(task_dir))
    if testset is None:
        return None
    return _compute_status(Path(task_dir), get_repo_root(), testset, ref=ref)


def cmd_oracle_run(args: argparse.Namespace) -> int:
    """`oracle-run <task> <case> [--cap-min M] [--detach]` (A4): run the case's `oracle.cmd` through the machine routing
    of `run`, tee to `<task>/runs/<case>/oracle-<ts>.log`, append one row to `<task>/oracle-runs.jsonl`."""
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir() or _require_testset_file(task_dir) is None:
        print(f"validation_status: task dir/testset not found: {task_dir}", file=sys.stderr)
        return 1
    testset = _load_testset(task_dir)
    cid = args.case_id
    case = next((c for c in (testset.get("cases") or []) if isinstance(c, dict) and c.get("id") == cid), None) \
        if isinstance(testset, dict) else None
    blk = _ml_eligible(case) if case is not None else None
    if blk is None:
        print("MODEL-LIMIT-REFUSED ML-NOT-ELIGIBLE", file=sys.stderr)
        return 2
    status = _compute_status(task_dir, repo_root, testset)
    entry = _ml_status_entry(status, cid)
    if entry is None or entry.get("state") != "fresh" or not entry.get("fail_final"):
        print("MODEL-LIMIT-REFUSED ML-NOT-FAIL-FINAL", file=sys.stderr)
        return 2
    if not args.cap_min > 0:
        print("validation_status: oracle-run --cap-min must be > 0", file=sys.stderr)
        return 2
    bucket, _slug = _classify_pid((case.get("provenance") or {}).get("pid", ""))
    machine = _resolve_machine(case, bucket)
    exec_wrapper = os.environ.get("LAIATH_GPU_EXEC") if machine == "gpu" else None
    if machine == "gpu" and not exec_wrapper:
        print("[validation_status] EXEC-REFUSED no-gpu-exec", flush=True)
        return 6
    cmd_text = blk["oracle"]["cmd"]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"oracle-{ts}"
    case_tag = f"oracle-{cid}-{ts}-{secrets.token_hex(2)}"
    runs_dir = task_dir / RUNS_DIR / cid
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / f"{name}.log"
    cap, live, case_env = _make_watch(
        repo_root, task_dir, runs_dir, name, cid, case_tag, log_path, machine, exec_wrapper, cmd_text)
    cap_s = max(1, int(round(args.cap_min * 60)))
    live.cap_s = cap_s
    print(f"[validation_status] CAP case={cid} cap_s={cap_s} basis=oracle-run --cap-min", flush=True)
    if machine == "gpu":
        cmd = _gpu_wrapped_cmd(exec_wrapper, case_tag, "", cmd_text)
    else:
        cmd = _host_helper_local(cmd_text)
    watched = _spawn_and_watch(
        cmd, log_path, repo_root, cap=cap, live=live, case_timeout=float(cap_s), cap_s=cap_s, case_env=case_env)
    rc = int(watched["exit_code"])
    # the moment dump of the oracle run (a cap kill or non-zero rc is non-PASS), before the log is hashed
    _moment_emit(watched["moment"], log_path, rc != 0 or bool(watched["timed_out"]))
    row = {"case": cid, "commit": status.get("head_commit", ""), "ts": datetime.now(timezone.utc).isoformat(),
           "log": str(log_path), "rc": rc, "log_sha256": _file_sha256(log_path)}
    with (task_dir / ORACLE_RUNS_FILE).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"ORACLE-RUN {cid} rc={rc} log={log_path}", flush=True)
    return 0 if rc == 0 else 1


def _prereq_changed(case: dict, cid: str, cases: list[dict], entries: dict,
                    by_case: dict, deps_same) -> bool:
    """True iff an `after:` prerequisite (transitive) of `case` changed since `cid`'s
    latest FAIL: its deps differ between that FAIL's tree and the judged ref
    (`deps_same(id, fail_tree)` is False), or its latest run is keyed differently from its
    last run at/before the FAIL. A legacy FAIL record without a tree falls back to
    "the prerequisite is not fresh"."""
    fail = by_case[cid][-1]
    fail_ts = _run_ts_key(fail)
    by_id = {c.get("id"): c for c in cases if _hashable(c.get("id"))}
    seen: set = set()
    todo = list(case.get("after") or [])
    while todo:
        ref = todo.pop()
        if ref in seen or not _hashable(ref) or ref not in by_id:
            continue
        seen.add(ref)
        e, runs = entries.get(ref), by_case.get(ref, [])
        if fail.get("tree"):
            if not deps_same(ref, fail["tree"]):
                return True
        elif e is None or e.get("state") != "fresh" or not runs:
            return True
        then = [r for r in runs if _run_ts_key(r) <= fail_ts]
        if then and not _same_run_key(
                then[-1], runs[-1], lambda a, b, r=ref: deps_same(r, a, b)):
            return True
        todo.extend(by_id[ref].get("after") or [])
    return False


def _fresh_pass_count(case_runs: list[dict], same_tree=None) -> int:
    """Consecutive latest runs (on the latest run's code) that PASS.

    A smoke case gets its 2nd pass from the following full run on the same
    code (skill §1 rule 3); this counts how many such consecutive PASSes
    exist, satisfying CLAUDE.md §5's >=2x rule.

    `tree` records are keyed by content: same def_hash and the same tree (sha
    equal, else `same_tree(a, b)` -- equal on the case's paths). Legacy
    records keep the (commit, fingerprint, def_hash) key.
    """
    if not case_runs:
        return 0
    latest = case_runs[-1]
    count = 0
    for r in reversed(case_runs):
        if r.get("outcome") != "PASS" or not _same_run_key(r, latest, same_tree):
            break
        count += 1
    return count


def _case_ra_ids(case: dict) -> list[str]:
    """The optional case key `ra: [RA-<n>]` (plan.md §6.3) as a list of id strings; anything else -> []."""
    v = case.get("ra")
    if v is None:
        return []
    return [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str)]


def _blocked_by(status: dict, case: dict, task_dir: Path | None = None) -> list[str]:
    """`<id>:<state|outcome>` for each direct `after` prerequisite of `case`
    that isn't fresh+PASS (WP2 D4; same semantics as `_smoke_red`). `status`
    is an already-built status dict (its `taxonomy` entries carry `state`/
    `last_outcome` per case id). With `task_dir`, the case's `ra: [RA-<n>]` ids that are not ok are
    appended as `RA-<n>:<outcome|unrun|unknown>` (`_ra_unmet`; `after` handling is unchanged)."""
    ra_red = _ra_unmet(task_dir, _case_ra_ids(case)) if task_dir is not None else []
    after = case.get("after") or []
    if not after:
        return ra_red
    entries_by_id: dict[str, dict] = {}
    for slugs in status["taxonomy"].values():
        for entries in slugs.values():
            for e in entries:
                entries_by_id[e["id"]] = e
    red: list[str] = []
    for ref in after:
        e = entries_by_id.get(ref)
        if e is None:
            red.append(f"{ref}:unknown")
        elif e["state"] != "fresh":
            red.append(f"{ref}:{e['state']}")
        elif e.get("last_outcome") != "PASS":
            red.append(f"{ref}:{e.get('last_outcome')}")
    return red + ra_red


def _run_ts_key(r: dict) -> tuple:
    """Sort key: run time (aware). Missing/unparseable timestamp sorts first."""
    try:
        dt = datetime.fromisoformat(str(r.get("timestamp") or ""))
    except ValueError:
        return (0, datetime.min.replace(tzinfo=timezone.utc))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (1, dt)


def _epic_meta(task_dir) -> dict | None:
    """task.json `meta.epic_tests` (dict) of an epic child, else None (R7: non-epic tasks never import epic_tests)."""
    try:
        d = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    meta = d.get("meta") if isinstance(d, dict) else None
    em = meta.get("epic_tests") if isinstance(meta, dict) else None
    return em if isinstance(em, dict) else None


def _epic_path(v, repo_root: Path, task_dir: Path):
    if not isinstance(v, str) or not v:
        return None
    p = Path(v)
    if p.is_absolute():
        return p
    for base in (Path(repo_root), Path(task_dir)):
        if (base / v).exists():
            return base / v
    return Path(repo_root) / v


def _terminal_of(task_dir: Path, head: str, entries_by_id: dict) -> tuple[str | None, list[str]]:
    """(summary.terminal, summary.terminal_ids) (A7, A16): "VALIDATION-FAIL" when the latest gate verdict at `head` is
    `fail` and every id of its `VALIDATION_FAIL <ids>:` reason is fail_final with no model_limit. Fail-safe: any
    exception (import error, malformed verdict line) gives (None, [])."""
    try:
        import check_verdict  # lazy; a failing import is the fail-safe path

        vfile = task_dir / check_verdict.FILE
        if vfile.is_file():  # A16: a malformed verdict line is the fail-safe path too (load() would skip it)
            for ln in vfile.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    json.loads(ln)
        rec = check_verdict.latest(task_dir, mode="gate", sha=head) if head else None
        if not isinstance(rec, dict) or rec.get("verdict") != "fail":
            return None, []
        ids = [i for i in check_verdict._fail_ids(rec.get("reason") or "") if i]
        if not ids:
            return None, []
        for i in ids:
            e = entries_by_id.get(i)
            if not isinstance(e, dict) or not e.get("fail_final") or e.get("model_limit"):
                return None, []
        return "VALIDATION-FAIL", ids
    except Exception:  # noqa: BLE001 - A16: never raise from the terminal computation
        return None, []


def _fail_final_next(cid: str, log: str, head12: str) -> str:
    return (f"NEXT: debug {cid} {log}; after debug returns CANNOT-FIX {cid}: "
            f"check CHECK-MODE: gate {head12}")


def _last_log(task_dir: Path, cid: str) -> str:
    """The artifact path of the newest run record of `cid` (committed or pending), or "-"."""
    recs = [r for n in (RUNS_FILE, "validation-pending.jsonl") for r in _read_runs(task_dir, n)
            if r.get("case") == cid and not r.get("at_base")]
    recs.sort(key=_run_ts_key)
    return str(recs[-1].get("artifact") or "-") if recs else "-"


def _ml_evidence(e: dict) -> str:
    ml = e.get("model_limit")
    return str((ml or {}).get("evidence") or "-") if isinstance(ml, dict) else "-"


def cmd_terminal(args: argparse.Namespace) -> int:
    """`terminal <task>`: recompute from the run records, integrity records and check-verdicts.jsonl (never from
    validation-status.json); one MODEL-LIMIT line per held model limit, then one TERMINAL line."""
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    st = status_now(task_dir, "HEAD") if task_dir.is_dir() else None
    if st is None:
        print("TERMINAL NONE")
        return 1
    entries = _entries_by_id(st)
    summ = st.get("summary") or {}
    for cid in summ.get("model_limits") or []:
        print(f"MODEL-LIMIT {cid} evidence={_ml_evidence(entries.get(cid) or {})}")
    sha12 = str(st.get("head_commit") or "")[:12]
    if summ.get("terminal") == "VALIDATION-FAIL":
        print(f"TERMINAL VALIDATION-FAIL {sha12} {' '.join(summ.get('terminal_ids') or [])}")
        return 0
    if summ.get("gate_clear"):
        print(f"TERMINAL GATE-CLEAR {sha12}")
        return 0
    print("TERMINAL NONE")
    return 1


def _epic_gate(em: dict, task_dir: Path, repo_root: Path, testset: dict, entries_by_id: dict,
               taxonomy: dict, head: str) -> tuple[bool, dict]:
    """(epic_ok, summary.epic) of an epic child (plan.md §4, §5). Fails closed on any unreadable input."""
    import epic_tests  # lazy: only an epic child needs it

    ei = testset.get("epic_items") if isinstance(testset.get("epic_items"), dict) else {}
    run_items: dict[str, str] = {}
    for it in em.get("run") or []:
        cs = ei.get(it) if isinstance(ei.get(it), list) else []
        run_items[it] = epic_tests.agg_states(
            [epic_tests.case_state(entries_by_id.get(c), entries_by_id) for c in cs]) if cs else "unrun"
    ok = all(v in epic_tests.ACCEPTED_STATES for v in run_items.values())
    final = bool(em.get("final"))
    if final:
        ok = ok and bool(head)
        accepted = False
        tf = _epic_path(em.get("tests_file"), repo_root, task_dir)
        try:
            tj = json.loads(tf.read_text(encoding="utf-8")) if tf is not None and tf.is_file() else None
        except (OSError, ValueError):
            tj = None
        if isinstance(tj, dict) and tj.get("accepted") is True and bool(head) and tj.get("head") == head:
            accepted = True
        ok = ok and accepted
        try:
            pf = _epic_path(em.get("plan_file"), repo_root, task_dir)
            plan = epic_tests.load_plan(pf) if pf is not None else None
        except (OSError, ValueError):
            plan = None
        if plan is None:
            ok = False
        else:
            k = em.get("k")
            pd = _epic_path(em.get("parent"), repo_root, task_dir)
            holders = epic_tests.holders_of(pd if pd is not None and pd.is_dir() else None, self_k=k, self_dir=task_dir)
            statuses = {}
            for hk, hd in holders.items():
                if hk == k:  # self: this call's own in-memory status (no recursion)
                    statuses[hk] = {"head_commit": head, "taxonomy": taxonomy}
                else:
                    statuses[hk] = epic_tests.read_status(hd)
            if epic_tests.final_selection(plan, holders, statuses, head=head):
                ok = False
    deferred = {d["item"]: d["to"] for d in em.get("defer") or [] if isinstance(d, dict) and "item" in d and "to" in d}
    summ = {"k": em.get("k"), "stage": em.get("stage"), "session": em.get("session"), "final": final,
            "tiers": list(em.get("tiers") or []), "run_items": run_items, "deferred": deferred, "accepted": ok}
    return ok, summ


def _compute_status(
    task_dir: Path, repo_root: Path, testset: object,
    ref: str = "HEAD", extra_runs: tuple | list = (), credit_pending: bool = True,
) -> dict:
    """Build (but do not write) the validation-status.json dict for `testset`.

    `ref` is the tree-ish results are judged against ("HEAD" = committed view;
    a snapshot tree = working-tree view); `extra_runs` are added to the runs
    file's records (the pending records, for the working-tree view).

    `cmd_build` = this + write; `summary`/`_smoke_red` reuse this directly so
    neither has to write-then-read validation-status.json (WP2 §2).

    `testset` may be a non-mapping (a YAML list/scalar/`None` root) —
    normalized to `{}` here (empty case list) while the RAW value is still
    passed to `lint_testset` below so the testset-level G4 finding is
    preserved in `lint_errors`/`gate_ready`."""
    raw_testset = testset
    if not isinstance(testset, dict):
        testset = {}
    cases = testset.get("cases") or []
    import task_types
    lite = task_types.lite_kind(testset.get("task_type"))
    _pr_bind(task_dir, repo_root)  # pr-review: the record consumers below judge two roots (R1-A)

    if ref == "HEAD" and not extra_runs and credit_pending:
        # R15: a pending record whose tree equals HEAD on its case's paths tested committed code.
        extra_runs = [
            {**r, "pending": True}
            for r in _valid_pending(task_dir, repo_root, raw_testset, "HEAD", key="promoted") if not r.get("at_base")
        ]
    all_runs = [r for r in _read_runs(task_dir) if not r.get("at_base")]  # at-base baselines never feed the HEAD gate
    committed_runs = list(all_runs)
    all_runs = sorted(all_runs + list(extra_runs), key=_run_ts_key)
    by_case = _latest_runs_per_case(all_runs)
    _note_abs_deps(raw_testset)

    rc, head_out, _ = _run_git_command(["rev-parse", "HEAD"], cwd=_measure_root(repo_root))
    trusted_head = ""
    if _pr_split(repo_root) is not None:
        _rc_t, th_out, _ = _run_git_command(["rev-parse", "HEAD"], cwd=_PR_TREES[0])
        trusted_head = th_out.strip() if _rc_t == 0 else ""
    if rc == 0:
        head = head_out.strip()
    else:
        head = ""
        print(
            f"validation_status.py: WARNING: could not resolve HEAD in {repo_root} "
            f"(rc={rc}); head_commit will be empty and staleness checks may be unreliable",
            file=sys.stderr,
        )

    taxonomy: dict[str, dict[str, list[dict]]] = {}
    entries_by_id: dict[str, dict] = {}
    unclassified_ids: list[str] = []
    machine_errors: list[str] = []
    counts = {"fresh": 0, "stale": 0, "not_run": 0}
    gate_ready = True
    key_edit_ids: list[str] = []
    driver_accepts = _driver_accepts(task_dir)
    carried_ids: list[str] = []
    ml_pending: list[tuple[str, dict, dict, list]] = []  # fresh FAIL of a case with a model_limit block
    ml_accepts = _ml_accept_records(task_dir)
    box_known = gpu_target.boxes(task_dir)  # once per call; {} = env-only launch, every record allowed

    for case in cases:
        cid = case.get("id", "")
        if not _hashable(cid):
            # G4 (unhashable id, e.g. list/mapping) is already reported by
            # lint_testset below; skip here instead of crashing on the
            # dict-key assignments (by_case.get, entries_by_id[cid]) further
            # down in this loop.
            continue
        pid = (case.get("provenance") or {}).get("pid", "")
        bucket, slug = _classify_pid(pid)
        if bucket == "unclassified":
            unclassified_ids.append(cid)

        machine_required = _resolve_machine(case, bucket)
        m_err = _machine_error(case, bucket)
        if m_err:
            machine_errors.append(f"{cid}: {m_err}")

        case_runs = [_never_ran_view(r, task_dir, repo_root) for r in by_case.get(cid, [])]
        entry: dict = {
            "id": cid, "title": case.get("title", ""), "tier": _case_tier(case),
            "machine_required": machine_required,
            "passes_needed": 1 if _run_once_case(case) else declared_passes(case),
        }
        if _run_once_case(case):
            entry["run_once"] = True
        if pid:
            entry["pid"] = pid
        if case.get("run") is not None:
            entry["run"] = case.get("run")
        for field in ("pass", "evidence_required", "prompt_source", "new", "baseline", "est_min", "cost"):
            if field in case:
                entry[field] = case[field]
        if isinstance(case.get("acs"), list):
            entry["acs"] = case["acs"]

        box_pol = _box_policy(case, pid)
        entry["box_policy"] = box_pol
        box_denied = False
        if case_runs:
            _allowed = [r for r in case_runs if _box_allowed(r, box_pol, task_dir, box_known)]
            if _allowed:
                case_runs = _allowed
            else:
                box_denied = True

        prep_pass = _prep_pass(task_dir, case) if entry["tier"] == "prep" else None
        if prep_pass:
            # C-ONESHOT: one PASS record at any commit satisfies a prep case in every view; never stale.
            entry.update(
                state="fresh", stale_reasons=[], changed_paths=[], passes_needed=1, fresh_pass_count=1,
                last_outcome="PASS", last_commit=prep_pass.get("commit", ""), last_run_at=prep_pass.get("timestamp"),
                machine=prep_pass.get("machine"), device=prep_pass.get("device"),
                one_shot={"commit": prep_pass.get("commit", ""), "at": prep_pass.get("timestamp")},
            )
            counts["fresh"] += 1
        elif not case_runs:
            entry.update(
                state="not_run", stale_reasons=[], changed_paths=[], fresh_pass_count=0,
                machine=None, device=None, box=None,
            )
            counts["not_run"] += 1
            gate_ready = False
        elif box_denied:
            # Records exist, but none from a box the case's policy allows: not evidence for this case.
            last = case_runs[-1]
            entry.update(
                state="stale", stale_reasons=["box"], changed_paths=[], fresh_pass_count=0,
                last_outcome=last.get("outcome"), last_commit=last.get("commit", ""),
                last_run_at=last.get("timestamp"), machine=last.get("machine"), device=last.get("device"),
                box=last.get("box"),
            )
            counts["stale"] += 1
            gate_ready = False
        else:
            latest = case_runs[-1]
            run_commit = latest.get("commit", "")
            reasons: list[str] = []
            changed: list[str] = []
            normalized: list[str] = []
            ignored: list[str] = []
            gpu_pins = _gpu_pins(case)

            specs = _pathspecs(*_case_deps(case, testset))
            if latest.get("tree"):
                # Content-keyed record: valid iff its tree equals `ref` on the case's paths.
                rc_diff, changed, msg, normalized, ignored = _tree_diff(
                    repo_root, latest["tree"], ref, specs, rs=_case_rs_mode(case), gpu=gpu_pins,
                    case=case, task_dir=task_dir,
                )
                if rc_diff == 1:
                    reasons.append("pr-tree" if msg == "pr-tree" else "code")
                elif rc_diff != 0:
                    reasons.append(f"diff-error: {msg[:200]}")
            elif not run_commit:
                reasons.append("code")
            else:
                if run_commit != head or ref != "HEAD":
                    rc_diff, changed, msg, _norm, ignored = _tree_diff(
                        repo_root, run_commit, ref, specs, rs=_case_rs_mode(case), gpu=gpu_pins,
                        case=case, task_dir=task_dir,
                    )
                    if rc_diff == 1:
                        reasons.append("code")
                    elif rc_diff != 0:
                        reasons.append(f"diff-error: {msg[:200]}")
                # Legacy record: a non-empty fingerprint means the run was on a
                # dirty tree, i.e. not a committed-code result.
                recorded_fingerprint = latest.get("fingerprint")
                if recorded_fingerprint and recorded_fingerprint != EMPTY_FP and "code" not in reasons:
                    reasons.append("code")

            # Committed view: judged against the promoted key; working views: against the current files.
            promoted = _promoted_key(task_dir, case, committed_runs) if ref == "HEAD" else None
            want = promoted if promoted is not None else _case_key(case, task_dir)
            if latest.get("def_hash") and want.get("def_hash") and latest["def_hash"] != want["def_hash"]:
                reasons.append("def")
            if "drivers" in latest and "drivers" in want and _drivers_differ(latest["drivers"], want["drivers"], case, task_dir):
                reasons.append("driver")
            edits = _key_edits(case, task_dir, promoted)

            remote_commit = latest.get("remote_commit")
            # A dirty GPU run syncs a snapshot commit, not HEAD.
            expected_remote = latest.get("sync_commit") or run_commit
            if remote_commit and expected_remote and remote_commit != expected_remote:
                reasons.append("remote")

            carry = _carry(case, entry, latest, want, task_dir, driver_accepts) if "driver" in reasons else None
            if carry:
                reasons.remove("driver")
            elif reasons == ["code"]:
                carry = _dep_carry(case, entry, latest, ref, changed, repo_root, task_dir, driver_accepts)
                if carry:
                    reasons.remove("code")
            state = "stale" if reasons else "fresh"
            if state == "fresh" and carry:
                entry["carried"] = carry
                carried_ids.append(cid)
            if any("drivers" in r for r in case_runs):
                pair = _driver_pair(case, task_dir)
                case_runs = [{**r, "drivers": _drivers_norm(r["drivers"], case, task_dir, pair)} if "drivers" in r else r
                             for r in case_runs]
            same_tree_fn = (
                lambda a, b, s=specs, rw=_case_rs_mode(case), gp=gpu_pins: _tree_diff(
                    repo_root, a, b, s, rs=rw, gpu=gp, case=case, task_dir=task_dir
                )[0] == 0
            )
            if state == "fresh" and not _run_once_case(case) and _same_key_fail(case_runs, same_tree_fn):
                entry["passes_needed"] = 2
                entry["passes_flip"] = True
            if state == "fresh":
                ff, fc = _fail_flags(case_runs, same_tree_fn, run_once=_run_once_case(case))
                if ff:
                    entry["fail_final"] = True
                if fc:
                    entry["fail_confirmed"] = True
            entry.update(
                state=state,
                stale_reasons=reasons,
                changed_paths=changed[:5],
                fresh_pass_count=(
                    _fresh_pass_count(case_runs, same_tree_fn) if state == "fresh" else 0
                ),
                last_outcome=latest.get("outcome"),
                last_commit=run_commit,
                last_run_at=latest.get("timestamp"),
                machine=latest.get("machine"),
                device=latest.get("device"),
                box=latest.get("box"),
            )
            if edits:
                entry["key_edits"] = edits
                key_edit_ids.append(cid)
            if normalized:
                entry["normalized_paths"] = normalized
            if ignored:
                entry["ignored_paths"] = ignored
            if latest.get("tree"):
                entry["verified_tree"] = latest["tree"]
            if latest.get("pending"):
                entry["from_pending"] = True
            if latest.get("outcome") == "INCONCLUSIVE" and latest.get("inconclusive_reason"):
                entry["inconclusive_reason"] = latest["inconclusive_reason"]
            if latest.get("outcome") == "INCONCLUSIVE" and latest.get("skip_reason"):
                entry["skip_reason"] = latest["skip_reason"]
            if "perf" in latest:
                entry["perf"] = latest["perf"]
            if "phases" in latest:
                entry["phases"] = latest["phases"]
            if latest.get("metric_failures"):
                entry["metric_failures"] = latest["metric_failures"]
            counts[state] += 1

            if state == "fresh" and latest.get("outcome") == "FAIL" and _ml_eligible(case) is not None:
                ml_pending.append((cid, case, entry, case_runs))  # settled after the loop (needs parity_case runs)
            elif state != "fresh" or latest.get("outcome") != "PASS":
                gate_ready = False
            elif entry["fresh_pass_count"] < entry["passes_needed"]:
                gate_ready = False
            est_m = case.get("est_min")
            dur = latest.get("duration_s")
            if (isinstance(est_m, (int, float)) and not isinstance(est_m, bool) and est_m > 0
                    and isinstance(dur, (int, float)) and dur > 120 * est_m):
                entry["est_low"] = round(dur / 60, 2)

        entries_by_id[cid] = entry
        taxonomy.setdefault(bucket, {}).setdefault(slug, []).append(entry)

    for ml_cid, ml_case, ml_entry, ml_runs in ml_pending:
        ml_hold = _ml_hold(task_dir, repo_root, ml_case, ml_runs, entries_by_id, ml_accepts.get(ml_cid))
        if ml_hold is not None:
            ml_entry["model_limit"] = ml_hold
        else:
            gate_ready = False
    lint_errors, lint_warnings = lint_testset(raw_testset, task_dir=task_dir)  # same view as `lint` (red-team file gates)
    integrity_all = _integrity_state(task_dir, repo_root, cases)
    integrity_open = [f[0] for f in _integrity_open(task_dir, integrity_all)]
    skipped = next((f[2] for f in integrity_all if f[0] == _CHECK_KEY), None)
    gate_ready_final = (
        gate_ready and not unclassified_ids and not machine_errors and not lint_errors and not key_edit_ids
    )
    epic_meta = _epic_meta(task_dir)
    epic_ok, summary_epic = True, None
    if epic_meta is not None:
        epic_ok, summary_epic = _epic_gate(epic_meta, task_dir, repo_root, testset, entries_by_id, taxonomy, head)
    terminal, terminal_ids = _terminal_of(task_dir, head, entries_by_id)
    ru = repo_ult.state_at(task_dir, head)
    ru_rec = repo_ult.latest_at(task_dir, head)
    ru_top = None
    if ru_rec is not None:
        ru_top = {
            "kind": ru_rec.get("kind"), "outcome": ru_rec.get("outcome"), "ts": ru_rec.get("ts"),
            "reason": ru_rec.get("reason"), "gpu": ru_rec.get("gpu"),
            "stages": {
                s: {"result": (v or {}).get("result"), "counts": (v or {}).get("counts")}
                for s, v in (ru_rec.get("stages") or {}).items() if isinstance(v, dict)
            },
        }

    status = {
        "schema": "validation-status/v1",
        "task": testset.get("task", task_dir.name),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "head_commit": head,
        "taxonomy": taxonomy,
        "unclassified_case_ids": unclassified_ids,
        "est_low": [cid for cid, e in entries_by_id.items() if "est_low" in e],
        "machine_errors": machine_errors,
        "lint_errors": [{"rule": r, "case": c, "msg": m} for r, c, m in lint_errors],
        "lint_warnings": [{"rule": r, "case": c, "msg": m} for r, c, m in lint_warnings],
        "integrity_pending": integrity_open,
        "repo_ult": ru_top,
        "summary": {
            "total_cases": len(cases),
            "fresh": counts["fresh"],
            "stale": counts["stale"],
            "not_run": counts["not_run"],
            "gate_ready": gate_ready_final,
            "integrity_pending": len(integrity_open),
            "key_edits": key_edit_ids,
            "carried": sorted(carried_ids),
            "model_limits": sorted(e["id"] for e in entries_by_id.values() if e.get("model_limit")),
            "terminal": terminal,
            "terminal_ids": terminal_ids,
            "protected_check": f"skipped:{skipped}" if skipped else "ok",
            # Single place every "is the gate clear" input is combined (hook-error records extend it later).
            "repo_ult": ru,
            # Lite finish (plan.md C5): a FL / DL testset needs no local repo-ult record; repo_ult.REPO_ULT_SKIPPED: no task needs one.
            "lite": lite,
            "gate_clear": gate_ready_final and not integrity_open and (repo_ult.REPO_ULT_SKIPPED or ru in repo_ult.GREEN_STATES or lite is not None) and epic_ok,
        },
    }
    if summary_epic is not None:
        status["summary"]["epic"] = summary_epic
    if trusted_head:
        status["trusted_head"] = trusted_head
    if "task_type" in testset:
        status["task_type"] = testset["task_type"]
    if "coverage" in testset:
        status["coverage"] = testset["coverage"]
    if "mandatory" in testset:
        status["mandatory"] = testset["mandatory"]

    by_case_def = {c.get("id"): c for c in cases if _hashable(c.get("id"))}

    def _deps_same(pid: str, a: str, b: str = ref) -> bool:
        p = by_case_def[pid]
        return _tree_diff(repo_root, a, b, _pathspecs(*_case_deps(p, testset)),
                          rs=_case_rs_mode(p), gpu=_gpu_pins(p), case=p, task_dir=task_dir)[0] == 0

    _norm_cache: dict = {}

    def _norm_by_case() -> dict:
        """by_case with each run's `drivers` mapped to the new-hash domain (legacy hash of the current files == new hash)."""
        if not _norm_cache:
            for k, runs in by_case.items():
                c = by_case_def.get(k)
                if c is not None and any("drivers" in r for r in runs):
                    pair = _driver_pair(c, task_dir)
                    runs = [{**r, "drivers": _drivers_norm(r["drivers"], c, task_dir, pair)} if "drivers" in r else r
                            for r in runs]
                _norm_cache[k] = runs
        return _norm_cache

    # WP2 R3/D4: `after` prerequisites -- computed as a second pass since a
    # prerequisite's own entry (built above, in yaml-declaration order) must
    # already exist regardless of where in `cases` it's listed.
    for case in cases:
        cid = case.get("id", "")
        if not _hashable(cid):
            continue
        entry = entries_by_id.get(cid)
        if entry is None or not (case.get("after") or case.get("ra")):
            continue
        if case.get("after") and entry.get("fail_final") and _prereq_changed(
                case, cid, cases, entries_by_id, _norm_by_case(), _deps_same):
            entry.pop("fail_final", None)
            entry.pop("fail_confirmed", None)
        blocked = _blocked_by(status, case, task_dir)
        if blocked:
            entry["blocked_by"] = blocked

    return status


def cmd_build(args: argparse.Namespace) -> int:
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return 1

    if _require_testset_file(task_dir) is None:
        return 1
    testset = _load_testset(task_dir)

    status = _compute_status(task_dir, repo_root, testset)

    out_path = task_dir / STATUS_FILE
    # Rewrite only on a content change (generated_at aside): a pending run rebuilds the committed
    # status (RT-01) but must leave the file byte-identical when the committed view did not move.
    try:
        old = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = None
    if not (isinstance(old, dict) and {**old, "generated_at": None} == {**status, "generated_at": None}):
        out_path.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} (gate_ready={status['summary']['gate_ready']})")
    return 0


# =============================================================================
# Testset integrity guard (plan §2.3 M3) + protected-path diff flag (§2.4 M4)
# =============================================================================

INTEGRITY_FILE = "testset-integrity.jsonl"
_PROTECTED_PREFIXES = (".claude/", ".laiath/scripts/", ".harness/")
_GUARD_PATHS = (
    ".claude/hooks/protected-path-gate.py", ".claude/settings.json",
    ".laiath/scripts/validation_status.py", ".laiath/scripts/validation_lint.py",
    ".claude/hooks/_hook_errors.py", ".claude/hooks/hook-compile-check.py",
    ".laiath/scripts/repo_ult.py", ".laiath/scripts/repo_ult_stages_local.py",
)


def _canonical_case(case: dict) -> dict:
    return json.loads(json.dumps(case, sort_keys=True, default=str))


def _case_sha(case: dict | None) -> str:
    if case is None:
        return "removed"
    return hashlib.sha256(json.dumps(_canonical_case(case), sort_keys=True).encode("utf-8")).hexdigest()


def _is_protected(path: str) -> bool:
    return path.startswith(_PROTECTED_PREFIXES) or path.rsplit("/", 1)[-1] in ("Cargo.toml", "Cargo.lock")


_CHECK_KEY = "protected-check:unavailable"


def _protected_changes(repo_root: Path, base: str | None) -> tuple[dict[str, str], str | None]:
    """({protected path: blob sha | 'deleted'}, unavailable-reason | None): paths changed between `base` and the
    working tree (tracked + untracked). A reason means the check could not run (fail-open must stay visible)."""
    if not base:
        if _BASE_NOTE.startswith("BASE-STOP"):
            return {}, _BASE_NOTE
        return {}, f"no base resolved ({_BASE_TEXT})" + (f"; {_BASE_NOTE}" if _BASE_NOTE else "")
    rc, out, err = _run_git_command(["diff", "--name-only", _merge_base_or_base(repo_root, base)], cwd=repo_root)
    if rc != 0:
        return {}, f"git diff vs {base} failed: {(err or '').strip()[:120] or rc}"
    paths = {l.strip() for l in out.splitlines() if l.strip()}
    rc, st, _ = _run_git_command(["status", "--porcelain", "--untracked-files=all"], cwd=repo_root)
    if rc == 0:
        paths |= {l[3:].strip() for l in st.splitlines() if l.startswith("??")}
    res: dict[str, str] = {}
    for p in sorted(paths):
        if not _is_protected(p):
            continue
        if not (repo_root / p).is_file():
            res[p] = "deleted"
            continue
        res[p] = "unknown"
    existing = [p for p, v in res.items() if v == "unknown"]
    for i in range(0, len(existing), 200):  # one git process (paths as args: _run_git_command has no stdin)
        chunk = existing[i:i + 200]
        rc, h, _ = _run_git_command(["hash-object", "--"] + chunk, cwd=repo_root)
        shas = h.split() if rc == 0 else []
        if len(shas) == len(chunk):
            res.update(zip(chunk, shas))
    return res, None


def _baseline_ok(r: dict) -> bool:
    return bool(r.get("case")) and not r.get("at_base") and r.get("outcome") != "PASS" and isinstance(r.get("case_def"), dict)


def _anchor_baselines(task_dir: Path, records: list[dict]) -> None:
    """Persist the first-fail baseline of each case as an anchor line in INTEGRITY_FILE (tool-only file), so it
    survives promote/unlink of pending. Written only when no anchor with an earlier-or-equal timestamp exists."""
    anchors: dict[str, tuple] = {}
    for a in _read_runs(task_dir, INTEGRITY_FILE):
        if "baseline" in a:
            k = _run_ts_key(a)
            if a["baseline"] not in anchors or k < anchors[a["baseline"]]:
                anchors[a["baseline"]] = k
    lines = []
    for r in sorted(records, key=_run_ts_key):
        cid = r.get("case")
        if not _baseline_ok(r):
            continue
        k = _run_ts_key(r)
        if cid in anchors and anchors[cid] <= k:
            continue
        anchors[cid] = k
        lines.append(json.dumps({"baseline": cid, "outcome": r.get("outcome"), "timestamp": r.get("timestamp"),
                                 "commit": r.get("commit", ""), "case_def": r["case_def"],
                                 **({"drivers": r["drivers"]} if r.get("drivers") else {})}, ensure_ascii=False))
    if lines:
        with (task_dir / INTEGRITY_FILE).open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def _integrity_baselines(task_dir: Path) -> dict[str, dict]:
    """case id -> earliest non-PASS, non-at_base record with a case_def, from committed runs, ALL pending records
    and baseline anchors."""
    runs = _read_runs(task_dir) + _read_runs(task_dir, PENDING_FILE)
    runs += [{**a, "case": a["baseline"]} for a in _read_runs(task_dir, INTEGRITY_FILE) if "baseline" in a]
    out: dict[str, dict] = {}
    for r in sorted(runs, key=_run_ts_key):
        cid = r.get("case")
        if cid and cid not in out and _baseline_ok(r):
            out[cid] = r
    return out


def _key_refs(task_dir: Path) -> dict[str, dict]:
    """case id -> {"drivers": record with the field, "def": record with def_hash/case_def}: the EARLIEST such record
    over runs, pending, at_base and the promote-written pending history (a promote never moves it)."""
    recs: list[dict] = []
    for name in (RUNS_FILE, PENDING_FILE, PENDING_HISTORY_FILE):
        for r in _read_runs(task_dir, name):
            r = dict(r)
            r["_src"] = name
            recs.append(r)
    out: dict[str, dict] = {}
    for r in sorted(recs, key=_run_ts_key):
        cid = r.get("case")
        if not cid:
            continue
        slot = out.setdefault(cid, {})
        if "drivers" in r:
            slot.setdefault("drivers", r)
        if r.get("def_hash") or isinstance(r.get("case_def"), dict):
            slot.setdefault("def", r)
    return out


def _dep_probe(repo_root: Path, task_dir: Path, case: dict, testset: dict, p: dict) -> tuple[str, list[str], list[str]] | None:
    """(working snapshot, changed `driver_carry` paths, other changed deps) when the tracked driver paths of `case`
    differ between its PASS record `p` and the working tree, else None."""
    dc = case.get("driver_carry")
    paths = dc.get("paths") if isinstance(dc, dict) else None
    if not paths or p.get("outcome") != "PASS" or not p.get("tree"):
        return None
    specs = _pathspecs(*_case_deps(case, testset))
    snap = _snapshot(repo_root, specs)
    if not snap:
        return None
    rc, changed, _m, _n, _i = _tree_diff(
        repo_root, p["tree"], snap, specs, rs=_case_rs_mode(case), gpu=_gpu_pins(case), case=case, task_dir=task_dir)
    if rc != 1:
        return None
    mine = [c for c in changed if c in paths]
    if not mine:
        return None
    return snap, mine, [c for c in changed if c not in paths]


def _dep_finding(task_dir: Path, repo_root: Path, case: dict, acc: dict | None) -> tuple[str, str, str, str] | None:
    """driver:<id> `driver-dep-edited`: a carry candidate whose changed driver paths no accept has reviewed yet."""
    cid = case.get("id")
    mine = [r for r in _read_runs(task_dir) if r.get("case") == cid and not r.get("at_base")]
    if not mine:
        return None
    p = max(mine, key=_run_ts_key)
    probe = _dep_probe(repo_root, task_dir, case, {}, p)
    if probe is None or probe[2]:
        return None
    dep_tree = _snapshot(repo_root, _pathspecs(case["driver_carry"]["paths"], []))
    if not dep_tree or (acc is not None and acc.get("dep_tree") == dep_tree):
        return None
    names = probe[1]
    return (f"driver:{cid}", "driver-dep-edited",
            f"{', '.join(names)} changed since PASS {p.get('timestamp')}; review: git diff {p.get('commit')} -- {' '.join(names)}",
            f"dep:{dep_tree}")


def _key_findings(task_dir: Path, by_id: dict, repo_root: Path | None = None) -> list[tuple[str, str, str, str]]:
    """driver:<id> / def:<id>: a gitignored driver or the testset case changed after the case's reference record."""
    refs = _key_refs(task_dir)
    accepts: dict[str, dict] = {}
    for a in _read_runs(task_dir, INTEGRITY_FILE):
        if str(a.get("key", "")).startswith(("driver:", "def:")):
            accepts[a["key"]] = a
    snap = task_dir.as_posix() + "/" + SNAPSHOT_DIR
    out: list[tuple[str, str, str, str]] = []
    for cid, cur in by_id.items():
        ref = refs.get(cid) or {}
        acc = accepts.get(f"driver:{cid}")
        if acc is not None:
            ref_d, has_d = (None if acc.get("sha") == "none" else acc.get("sha")), True
        elif "drivers" in ref:
            ref_d, has_d = ref["drivers"]["drivers"], True
        else:
            ref_d, has_d = None, False
        if has_d:
            cur_d = _driver_hash(cur, task_dir)
            if _drivers_differ(ref_d, cur_d, cur, task_dir):
                r12 = (ref_d or "none")[:12]
                shot = f"ref snapshot {snap}/{r12}/" if ref_d and (task_dir / SNAPSHOT_DIR / r12).is_dir() else "no snapshot"
                out.append((f"driver:{cid}", "driver-edited", f"drivers {r12} -> {(cur_d or 'none')[:12]}; {shot}", cur_d or "none"))
        if repo_root is not None and isinstance(cur.get("driver_carry"), dict):
            dep_f = _dep_finding(task_dir, repo_root, cur, accepts.get(f"driver:{cid}"))
            if dep_f is not None:
                out.append(dep_f)
        acc = accepts.get(f"def:{cid}")
        ref_case: dict | None = None
        ref_h: str | None = None
        where = "no reference definition"
        if acc is not None and isinstance(acc.get("case_def"), dict):
            ref_case = acc["case_def"]
            ref_h = _case_def_hash(ref_case)
            where = f"{INTEGRITY_FILE} {acc.get('ts')}"
        elif "def" in ref:
            rec = ref["def"]
            ref_case = rec["case_def"] if isinstance(rec.get("case_def"), dict) else None
            ref_h = rec.get("def_hash") or _case_def_hash(ref_case)
            if ref_case is not None:
                where = f"{rec['_src']} {rec.get('timestamp')}"
        if ref_h is None:
            continue
        weak = weakening_findings(ref_case, _canonical_case(cur)) if ref_case is not None else []
        cur_h = _case_def_hash(cur)
        if cur_h != ref_h or weak:
            classes = ",".join(sorted({c for c, _d in weak})) or "-"
            out.append((f"def:{cid}", "testset-edited",
                        f"def_hash {ref_h[:12]} -> {cur_h[:12]}; weakening {classes}; "
                        + (where if where.startswith("no ") else f"ref {where}"), _case_sha(cur)))
    return out


def _integrity_state(
    task_dir: Path, repo_root: Path, cases: list, protected: dict[str, str] | None = None,
) -> list[tuple[str, str, str, str]]:
    """Findings as (key, class, detail, sha): case weakening vs first-fail baseline + protected path changes."""
    by_id = {c.get("id"): c for c in cases if isinstance(c, dict) and _hashable(c.get("id"))}
    findings: list[tuple[str, str, str, str]] = []
    for cid, rec in _integrity_baselines(task_dir).items():
        cur = by_id.get(cid)
        sha = _case_sha(cur)
        for cls, detail in weakening_findings(rec["case_def"], _canonical_case(cur) if cur is not None else None):
            findings.append((f"case:{cid}", cls, detail, sha))
    findings.extend(_key_findings(task_dir, by_id, repo_root))
    if protected is None:
        intake = (pr_review.load_intake(Path(task_dir)) or {}) if pr_run_env.is_pr_review(task_dir) else {}
        if intake.get("trusted_head_sha"):
            # pr-review: the trusted checkout's own protected edits since its head at intake (DA-8), not the PR tree
            protected, unavailable = _protected_changes(Path(__file__).resolve().parents[2], str(intake["trusted_head_sha"]))
        else:
            base = _resolve_required_base(argparse.Namespace(base=None), repo_root, task_dir)
            protected, unavailable = _protected_changes(repo_root, base)
        if unavailable:
            findings.append((_CHECK_KEY, "protected-check-unavailable", unavailable,
                             hashlib.sha256(unavailable.encode("utf-8")).hexdigest()))
    for p, sha in protected.items():
        findings.append((f"path:{p}", "protected-path", "changed vs base", sha))
    findings.extend(_hook_error_findings(task_dir, repo_root))
    findings.extend(_hook_compile_findings(repo_root))
    return findings


_HOOK_FILE_RE = re.compile(r"[\\/]\.claude[\\/]hooks[\\/]([\w.-]+\.py)")


def _hook_compile_findings(repo_root: Path) -> list[tuple[str, str, str, str]]:
    """(hook:<stem>:compile-now, 'hook-compile', detail, file sha) per registered hook (command and args
    strings of .claude/settings.json, plus _hook_errors.py when present) that does not compile; never acceptable."""
    hooks_dir = repo_root / ".claude" / "hooks"
    names: set[str] = set()
    out: list[tuple[str, str, str, str]] = []
    settings = repo_root / ".claude" / "settings.json"
    if settings.exists():
        raw = b""
        try:
            raw = settings.read_bytes()
            data = json.loads(raw.decode("utf-8"))
            stack = [data]
            while stack:
                v = stack.pop()
                if isinstance(v, dict):
                    for k, x in v.items():
                        if k == "command" and isinstance(x, str):
                            names.update(_HOOK_FILE_RE.findall(x))
                        elif k == "args" and isinstance(x, list):
                            for a in x:
                                if isinstance(a, str):
                                    names.update(_HOOK_FILE_RE.findall(a))
                        else:
                            stack.append(x)
                elif isinstance(v, list):
                    stack.extend(v)
        except (OSError, ValueError) as exc:
            line = getattr(exc, "lineno", 0)
            out.append(("hook:settings:compile-now", "hook-compile",
                        f".claude/settings.json:{line} {type(exc).__name__}: {str(exc)[:200]}",
                        hashlib.sha256(raw).hexdigest()))
    if (hooks_dir / "_hook_errors.py").exists():
        names.add("_hook_errors.py")
    for name in sorted(names):
        path = hooks_dir / name
        rel = f".claude/hooks/{name}"
        src = b""
        try:
            src = path.read_bytes()
            compile(src, str(path), "exec", dont_inherit=True)
        except (SyntaxError, ValueError, UnicodeDecodeError, OSError) as exc:
            line = getattr(exc, "lineno", None) or 0
            msg = str(getattr(exc, "msg", None) or exc).replace("\n", " ")[:200]
            out.append((f"hook:{Path(name).stem}:compile-now", "hook-compile",
                        f"{rel}:{line} {type(exc).__name__}: {msg}", hashlib.sha256(src).hexdigest()))
    return out


def _parse_iso_ts(v: Any) -> datetime | None:
    if not isinstance(v, str):
        return None
    try:
        d = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _hook_error_findings(task_dir: Path, repo_root: Path) -> list[tuple[str, str, str, str]]:
    """One (key, 'hook-error', detail, sha) per hook-error key from <task>/hook-errors.jsonl and the global
    <repo>/.laiath/.hook-errors.jsonl (global lines kept when ts[:10] >= task.json createdAt[:10]). Schema only."""
    created, created_ts = "", None
    try:
        tj = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        c = tj.get("createdAt")
        created = c[:10] if isinstance(c, str) else ""
        created_ts = _parse_iso_ts(tj.get("createdTs"))
    except (OSError, ValueError, AttributeError):
        pass
    if created_ts is None:
        try:
            datetime.fromisoformat(created)
        except ValueError:
            created = ""
    start_unknown = created_ts is None and not created
    sources = [(task_dir / "hook-errors.jsonl", False), (repo_root / ".laiath" / ".hook-errors.jsonl", True)]
    groups: dict[str, list[tuple[dict, str]]] = {}
    out: list[tuple[str, str, str, str]] = []
    global_skipped: list[str] = []
    for path, is_global in sources:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for no, raw in enumerate(lines, 1):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                rec = None
            key = rec.get("key") if isinstance(rec, dict) else None
            if not (isinstance(key, str) and key.startswith("hook:")):
                sha12 = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
                out.append((f"hook:unparsed:{sha12}", "hook-error-malformed",
                            f"malformed record {path.name}:{no}", hashlib.sha256(raw.encode("utf-8")).hexdigest()))
                continue
            ts = rec.get("ts")
            if is_global:
                if start_unknown:
                    global_skipped.append(raw)
                    continue
                rec_ts = _parse_iso_ts(ts)
                if rec_ts is not None:  # unparsable/missing ts stays visible
                    if created_ts is not None:
                        if rec_ts < created_ts:
                            continue
                    else:
                        try:
                            floor = datetime.fromisoformat(created).date() - timedelta(days=1)
                        except ValueError:
                            floor = None
                        if floor is not None and ts[:10] < floor.isoformat():
                            continue
            groups.setdefault(key, []).append((rec, raw))
    if start_unknown and global_skipped:
        msg = "task.json has no createdTs/createdAt: global hook-error log not attributable to this task"
        out.append(("hook:task-start-unknown", "hook-error", msg,
                    hashlib.sha256("\n".join(global_skipped).encode("utf-8")).hexdigest()))
    for key, items in groups.items():
        last = items[0][0]
        for rec, _raw in items:  # equal ts: the later record in read order wins
            if str(rec.get("ts") or "") >= str(last.get("ts") or ""):
                last = rec
        msg = str(last.get("msg", "")).replace("\r", " ").replace("\n", " ")
        detail = f"n={len(items)} mode={last.get('mode')} last={last.get('ts')} {last.get('exc_type')}: {msg}"
        sha = hashlib.sha256("\n".join(r for _, r in items).encode("utf-8")).hexdigest()
        out.append((key, "hook-error", detail, sha))
    return out


def _integrity_accepts(task_dir: Path) -> dict[str, str]:
    """key -> sha of the latest accept record."""
    return {r["key"]: r.get("sha", "") for r in _read_runs(task_dir, INTEGRITY_FILE) if "key" in r}


# C-SELECT (plan.md Revision 5, R5-A): closed list of test-runner SELECTION flags. `_twin_refusal` and `_integrity_open`
# are extended by a filter (`_selection_exempt`) instead of a new accept route; `validation_lint._knobs` is left as is
# (it is pure and has no RA access, and the knob-added finding must stay visible for the `check` --accept).
# Values match as a whole token and a complete id (Revision 7, C-SELECT-2).
SELECTION_FLAGS = ("--skip", "--deselect", "--ignore")
_SUITE_RUNNER = ".laiath/scripts/tests/_test_validation_status.py"
_SELECT_RULE = {
    "--deselect": "a complete node id <file>.py::<name> that prefixes no other test",
    "--ignore": "an existing file",
    "--skip": "an exact _test_validation_status.py suite name",
}


def _sel_token_in(v: str, text: str) -> bool:
    """`v` appears in `text` as a whole token: closed delimiter sets on both sides."""
    return re.search(r"""(?<![^\s'"=(])""" + re.escape(v) + r"""(?![^\s'");|&<>])""", text) is not None


def _sel_complete(tok: str, v: str, seg: str, repo_root: Path) -> bool:
    """`v` is a complete id for the runner that reads `tok` (fixed to that runner's own matching). False on any exception."""
    try:
        if tok == "--deselect":
            m = re.match(r"^(?P<file>[^\s:\[\]]+\.py)(?:::[A-Za-z_]\w*)+(?:\[[^\]\s]*\])?$", v)
            if not m:
                return False
            path = repo_root / m.group("file")
            if not path.is_file():
                return False
            if not v.endswith("]"):
                n = v.rsplit("::", 1)[1]
                text = path.read_text(encoding="utf-8", errors="replace")
                if re.search(r"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+" + re.escape(n) + r"\w", text, re.M):
                    return False
            return True
        if tok == "--ignore":
            return (repo_root / v).is_file()
        if tok == "--skip":
            if "," in v or not _sel_token_in(_SUITE_RUNNER, seg):
                return False
            tree = ast.parse((repo_root / _SUITE_RUNNER).read_text(encoding="utf-8"))
            for node in tree.body:
                if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_ALL_SUITES" for t in node.targets)):
                    return v in ast.literal_eval(node.value)
            return False
    except Exception:
        return False
    return False


def _selection_exempt(task_dir: Path, case: dict, tokens: set[str]) -> dict[str, list[str]]:
    """{token: ["<value> <RA-id>", ...]} for each selection token of `tokens` that needs no twin: it appears only in
    `run.cmd`, and every value it excludes is named by the `check.cmd` of an `ok` `unchanged-path` RA row the case lists
    in `ra:` whose cmd also names the task base sha (first 9 chars). Never raises (any failure -> {})."""
    try:
        want = {t for t in tokens if t in SELECTION_FLAGS}
        if not want or not isinstance(case, dict):
            return {}
        fl = _flat(case)
        run_cmd = fl.pop("run.cmd", None)
        if not isinstance(run_cmd, str):
            return {}
        other = _knobs(fl)
        want -= other
        if not want:
            return {}
        repo_root = get_repo_root()
        base = _resolve_required_base(argparse.Namespace(base=None), repo_root, task_dir)
        rc_b, out_b, _ = _run_git_command(["rev-parse", "--verify", f"{base}^{{commit}}"], cwd=repo_root) if base else (1, "", "")
        base_sha = out_b.strip() if rc_b == 0 else ""
        if not base_sha:
            return {}
        rows, _errs = _ra_load(task_dir)
        by_id = {r["id"]: r for r in rows}
        results = _ra_results(task_dir)
        ra_ids = _case_ra_ids(case)
        out: dict[str, list[str]] = {}
        for tok in sorted(want):
            values = [(v, seg) for seg in re.split(r"\n|&&|\|\||[;|]", run_cmd)
                      for v in re.findall(r"(?<![\w-])" + re.escape(tok) + r"""(?:=|[ \t]+)['"]?([^\s'"]+)""", seg)]
            if not values:
                continue
            proofs: list[str] = []
            for v, seg in values:
                hit = None
                if not _sel_complete(tok, v, seg, repo_root):
                    proofs = []
                    break
                for rid in ra_ids:
                    row = by_id.get(rid)
                    chk = row.get("check") if row else None
                    cmd = chk.get("cmd") if isinstance(chk, dict) else None
                    if (isinstance(cmd, str) and row.get("class") == "unchanged-path" and _sel_token_in(v, cmd)
                            and base_sha[:9] in cmd and _ra_state(row, results) == "ok"):
                        hit = f"{v} {rid}"
                        break
                if hit is None:
                    proofs = []
                    break
                proofs.append(hit)
            if proofs:
                out[tok] = proofs
        return out
    except Exception:
        return {}


def _knob_in_every_log(task_dir: Path, case: dict, tokens: set[str]) -> set[str]:
    """Subset of `tokens` that are `--flag`s of the case's declared `server.argv` and appear, same name and value, in
    EVERY logged SERVER_ARGV of the case's runs (at least one logged). Such a flag was already in force (a launcher
    knob), so no flag-less twin can exist. A flag the case's own driver sets per server is also covered (see the
    branch below). Never raises (any failure -> set())."""
    try:
        argv = (case.get("server") or {}).get("argv") if isinstance(case, dict) else None
        if not isinstance(argv, list) or not tokens:
            return set()
        declared, _d = _argv_map([t if isinstance(t, str) else str(t) for t in argv])
        want = {t for t in tokens if t in declared}
        if not want:
            return set()
        repo_root = get_repo_root()
        logged: list[dict] = []
        for r in _read_runs(task_dir) + _read_runs(task_dir, PENDING_FILE):
            if r.get("case") != case.get("id"):
                continue
            art = r.get("artifact")
            p = _ml_log_path(task_dir, repo_root, art)
            if p is None and isinstance(art, str) and art:
                cand = task_dir / RUNS_DIR / re.split(r"[\\/]", art)[-1]
                p = cand if cand.is_file() else None
            if p is None:
                continue
            for m in _SERVER_ARGV_RE.finditer(p.read_text(encoding="utf-8", errors="replace")):
                logged.append(_argv_map(shlex.split(m.group(1).strip()))[0])
        if not logged:
            return set()
        out = {t for t in want if all(t in lm and str(lm[t]) == str(declared[t]) for lm in logged)}
        # A driver that starts several servers may set the flag with a per-server value. The flag is still no knob when
        # run.cmd does not pass it, a driver script named in run.cmd holds it as a quoted literal, it is in EVERY logged
        # SERVER_ARGV (any value) and at least one line carries the declared value. Residual gap: a run.cmd option the
        # driver maps onto this flag under another name is not seen here.
        run_cmd = (case.get("run") or {}).get("cmd")
        if isinstance(run_cmd, str):
            srcs = []
            for tok in shlex.split(run_cmd, posix=True):
                f = repo_root / tok.removeprefix("./")
                if tok.endswith((".py", ".sh")) and f.is_file():
                    srcs.append(f.read_text(encoding="utf-8", errors="replace"))
            for t in want - out:
                if (not re.search(r"(?<![\w-])" + re.escape(t) + r"(?![\w-])", run_cmd)
                        and any(f'"{t}"' in src or f"'{t}'" in src for src in srcs)
                        and all(t in lm for lm in logged)
                        and any(str(lm[t]) == str(declared[t]) for lm in logged)):
                    out.add(t)
        return out
    except Exception:
        return set()


def _integrity_open(task_dir: Path, findings: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str]]:
    acc = _integrity_accepts(task_dir)
    twins = {r["key"]: r.get("twin") for r in _read_runs(task_dir, INTEGRITY_FILE) if "key" in r}
    knob_keys = {f[0] for f in findings if f[1] == "knob-added"}
    ts = _load_testset(task_dir) if knob_keys else None
    ids = {c.get("id") for c in (ts or {}).get("cases") or [] if isinstance(c, dict)}
    if knob_keys:  # C-SELECT: re-evaluated on every call; a key whose knob tokens are all exempt is no knob key
        by_case = {c.get("id"): c for c in (ts or {}).get("cases") or [] if isinstance(c, dict)}
        for k in list(knob_keys):
            toks = {f[2] for f in findings if f[0] == k and f[1] == "knob-added"}
            kc = by_case.get(k[5:]) or {}
            if not (toks - set(_selection_exempt(task_dir, kc, toks)) - _knob_in_every_log(task_dir, kc, toks)):
                knob_keys.discard(k)

    def closed(f: tuple[str, str, str, str]) -> bool:
        if acc.get(f[0]) != f[3]:
            return False
        return f[0] not in knob_keys or (bool(twins.get(f[0])) and twins[f[0]] in ids)

    return [f for f in findings if not closed(f)]


def _twin_refusal(task_dir: Path, cases: list, cid: str, twin: str | None) -> str | None:
    """Accept-time D2 check for `integrity --accept case:<cid>`: a REFUSED line, or None when fine/not knob-added."""
    base = _integrity_baselines(task_dir).get(cid)
    by_id = {c.get("id"): c for c in cases if isinstance(c, dict)}
    cur = by_id.get(cid)
    if base is None or cur is None:
        return None
    added = sorted(d for cls, d in weakening_findings(base["case_def"], _canonical_case(cur)) if cls == "knob-added")
    if not added:
        return None
    exempt = _selection_exempt(task_dir, cur, set(added))
    logged = _knob_in_every_log(task_dir, cur, set(added))
    added = [t for t in added if t not in exempt and t not in logged]
    if not added:
        return None
    if not twin:
        sel = "".join(f" (selection {t}: needs an ok unchanged-path RA in ra: naming each value as a whole token and base <sha9>;"
                      f" value: {_SELECT_RULE[t]})" for t in added if t in SELECTION_FLAGS)
        return f"REFUSED knob-added-needs-twin case:{cid} {' '.join(added)}{sel}"
    tw = by_id.get(twin)
    if tw is None or twin == cid:
        return f"REFUSED twin-invalid {twin} is not another case of this testset"
    shared = set(added) & _knobs(_flat(tw))
    if shared:
        return f"REFUSED twin-invalid {twin} carries the added knob(s) {' '.join(sorted(shared))}"

    def pats(c: dict) -> set:
        return {e.get("pattern") for e in c.get("evidence_required") or [] if isinstance(e, dict)}

    if not (pats(cur) & pats(tw)):
        return f"REFUSED twin-invalid {twin} shares no evidence_required pattern with {cid}"
    runs = [r for r in _read_runs(task_dir) + _read_runs(task_dir, PENDING_FILE) if r.get("case") == twin]
    if not runs or max(runs, key=_run_ts_key).get("outcome") != "PASS":
        return f"REFUSED twin-invalid {twin} latest record is not PASS"
    return None


CARRY_PROOF_CAP_S = 900  # basis: a harness pytest over the driver scripts; one unit-test file takes seconds


def _run_carry_proof(repo_root: Path, task_dir: Path, cid: str, cmd_text: str) -> tuple[int, Path]:
    """Run the `driver_carry.proof` command locally (cap `CARRY_PROOF_CAP_S`), log `<task>/runs/<id>/carry-<ts>.log`;
    writes no run record. -> (exit code, log path)."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"carry-{ts}"
    runs_dir = task_dir / RUNS_DIR / cid
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / f"{name}.log"
    cap, live, case_env = _make_watch(
        repo_root, task_dir, runs_dir, name, cid, f"carry-{cid}-{ts}-{secrets.token_hex(2)}", log_path, "local", None, cmd_text)
    live.cap_s = CARRY_PROOF_CAP_S
    watched = _spawn_and_watch(
        _host_helper_local(cmd_text), log_path, repo_root, cap=cap, live=live, case_timeout=float(CARRY_PROOF_CAP_S),
        cap_s=CARRY_PROOF_CAP_S, case_env=case_env)
    rc = int(watched["exit_code"])
    if rc == 0 and watched["timed_out"]:
        rc = 124
    _moment_emit(watched["moment"], log_path, rc != 0)
    return rc, log_path


def _dep_accept_field(
    task_dir: Path, repo_root: Path, case: dict, p: dict, probe: tuple[str, list[str], list[str]],
) -> tuple[dict | None, str | None]:
    """The `driver-deps` field of `--path-unchanged` (refusals 3-8 of harness-carry-design 2.2, proof last)."""
    _snap, mine, other = probe
    cid = case.get("id")
    if p.get("def_hash") and _case_def_hash(case) != p["def_hash"]:
        return None, f"refused: the pass criteria of {cid} changed since its PASS (def)"
    if other:
        return None, f"refused: engine dep changed: {other[0]}"
    if p.get("drivers") and _drivers_differ(p["drivers"], _driver_hash(case, task_dir), case, task_dir):
        return None, f"refused: task-dir drivers of {cid} also changed; accept them without --path-unchanged first"
    log = _ml_log_path(task_dir, repo_root, p.get("artifact"))
    if log is None or _file_sha256(log) != p.get("log_sha256"):
        return None, f"refused: PASS log of {cid} is missing or differs from its recorded log_sha256"
    text = log.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
    res = _match_evidence(case, text)
    if res["missing"] or res["metric_failures"]:
        return None, f"refused: replay of the PASS log of {cid} fails (missing {res['missing']}, metrics {res['metric_failures']})"
    cmd_text = case["driver_carry"].get("proof")
    rc, proof_log = _run_carry_proof(repo_root, task_dir, cid, cmd_text)
    if rc != 0:
        return None, f"refused: proof command exited {rc} (log {proof_log})"
    return {
        "kind": "driver-deps", "from": p.get("drivers"), "run_at": p.get("timestamp"),
        "tree_from": p["tree"], "commit_from": p.get("commit"),
        "dep_tree": _snapshot(repo_root, _pathspecs(case["driver_carry"]["paths"], [])), "paths": mine,
        "replay": {"log": str(log), "log_sha256": p.get("log_sha256"), "matched": len(res["matched"]),
                   "total": len(res["matched"]) + len(res["missing"])},
        "proof": {"cmd": cmd_text, "rc": rc, "log": str(proof_log), "log_sha256": _file_sha256(proof_log)},
    }, None


def _path_unchanged_field(
    task_dir: Path, cases: list, keys: list[str], repo_root: Path | None = None, testset: dict | None = None,
) -> tuple[dict | None, str | None]:
    """({from, run_at}, None) when `--path-unchanged` may be written for `keys`, else (None, refusal text)."""
    if len(keys) != 1 or not keys[0].startswith("driver:"):
        return None, "takes exactly one driver:<id> --accept key"
    cid = keys[0].split(":", 1)[1]
    case = next((c for c in cases if isinstance(c, dict) and c.get("id") == cid), None)
    if case is None:
        return None, f"unknown case {cid}"
    if _case_tier(case) != "tier2":
        return None, f"needs a tier2 case ({cid} is not)"
    mine = [r for r in _read_runs(task_dir) if r.get("case") == cid and not r.get("at_base")]
    if not mine:
        return None, f"{cid} has no committed run"
    p = max(mine, key=_run_ts_key)
    probe = None
    if isinstance(case.get("driver_carry"), dict) and p.get("outcome") == "PASS" and repo_root is not None:
        probe = _dep_probe(repo_root, task_dir, case, testset or {}, p)
    if probe is None and (p.get("outcome") != "PASS" or not p.get("drivers")):
        return None, f"needs the newest committed record of {cid} to be a PASS with drivers"
    pk = _run_ts_key(p)
    if any(r.get("case") == cid and r.get("outcome") == "FAIL" and _run_ts_key(r) > pk
           for r in _read_runs(task_dir, PENDING_FILE)):
        return None, f"refused: {cid} has a pending FAIL newer than its committed PASS"
    if probe is not None:
        return _dep_accept_field(task_dir, repo_root, case, p, probe)
    pd = p["drivers"]
    acc = _driver_accepts(task_dir).get(cid)
    if acc is not None:
        ref_d = None if acc.get("sha") == "none" else acc.get("sha")
    else:
        ref_d = ((_key_refs(task_dir).get(cid) or {}).get("drivers") or {}).get("drivers")
    pu = acc.get("path_unchanged") if acc else None
    if _drivers_differ(ref_d, pd, case, task_dir) and not (
        isinstance(pu, dict) and not _drivers_differ(pu.get("from"), pd, case, task_dir)
    ):
        return None, f"refused: the reviewed driver reference of {cid} is neither its PASS drivers nor carried from them"
    return {"from": pd, "run_at": p.get("timestamp")}, None


def cmd_integrity(args: argparse.Namespace) -> int:
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if task_dir.is_dir() and _is_light_task_without_testset(task_dir):
        print(f"validation_status: light task {task_dir.name} has no {TESTSET_FILE} (no testset by design); nothing to review")
        return 0
    if not task_dir.is_dir() or _require_testset_file(task_dir) is None:
        print(f"validation_status: task dir/testset not found: {task_dir}", file=sys.stderr)
        return 1
    testset = _load_testset(task_dir)
    cases = (testset.get("cases") or []) if isinstance(testset, dict) else []
    base = _resolve_required_base(argparse.Namespace(base=None), repo_root, task_dir)
    protected, unavailable = _protected_changes(repo_root, base)

    if args.accept:
        if len(args.reason or "") < 15:
            print("integrity: --reason of at least 15 characters is required with --accept", file=sys.stderr)
            return 2
        keys = args.accept
        batch = len(keys) > 1
        ts = datetime.now(timezone.utc).isoformat()
        recs = []
        pu_field = None
        if getattr(args, "path_unchanged", False):
            pu_field, refused = _path_unchanged_field(task_dir, cases, keys, repo_root, testset)
            if refused:
                print(f"integrity: --path-unchanged {refused}", file=sys.stderr)
                return 2
        for key in keys:
            if batch and (not key.startswith("path:") or key[5:] in _GUARD_PATHS):
                print(f"integrity: batch accept takes only non-guard path: keys ({key})", file=sys.stderr)
                return 2
            if key == _CHECK_KEY:
                sha = hashlib.sha256(unavailable.encode("utf-8")).hexdigest() if unavailable else None
            elif key.startswith("path:"):
                sha = protected.get(key[5:])
            elif key.startswith("case:"):
                by_id = {c.get("id"): c for c in cases if isinstance(c, dict)}
                sha = _case_sha(by_id.get(key[5:]))
                if sha is not None:
                    refused = _twin_refusal(task_dir, cases, key[5:], getattr(args, "twin", None))
                    if refused:
                        print(refused)
                        return 6
            elif key.startswith("driver:") or key.startswith("def:"):
                by_id = {c.get("id"): c for c in cases if isinstance(c, dict)}
                kcase = by_id.get(key.split(":", 1)[1])
                if kcase is None:
                    sha = None
                elif key.startswith("driver:"):
                    sha = _driver_hash(kcase, task_dir) or "none"
                    _snapshot_drivers(kcase, task_dir, sha)
                else:
                    sha = _case_sha(kcase)
            elif key.startswith("hook:"):
                sha = next((f[3] for f in _hook_error_findings(task_dir, repo_root) if f[0] == key), None)
            elif key.startswith("model-limit:"):
                ml_info, ml_refusal = _ml_validate(
                    task_dir, repo_root, testset, key[len("model-limit:"):], getattr(args, "oracle_evidence", None))
                if ml_refusal is not None:
                    print(f"MODEL-LIMIT-REFUSED {ml_refusal}", file=sys.stderr)
                    return 2
                sha = ml_info["sha"]
            else:
                sha = None
            if sha is None:
                print(f"integrity: unknown key {key}", file=sys.stderr)
                return 2
            recs.append({"key": key, "sha": sha, "reason": args.reason, "ts": ts})
            if key.startswith("model-limit:"):
                recs[-1].update({k: v for k, v in ml_info.items() if k != "sha"})
            if key.startswith("driver:") and kcase is not None and isinstance(kcase.get("driver_carry"), dict):
                dep_tree = _snapshot(repo_root, _pathspecs(kcase["driver_carry"].get("paths") or [], []))
                if dep_tree:
                    recs[-1]["dep_tree"] = dep_tree
            if key.startswith("def:"):
                recs[-1]["case_def"] = _canonical_case(kcase)
            if key.startswith("case:") and getattr(args, "twin", None):
                recs[-1]["twin"] = args.twin
            if pu_field is not None:
                recs[-1]["path_unchanged"] = {**pu_field, "to": sha}
        with (task_dir / INTEGRITY_FILE).open("a", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for rec in recs:
            if rec["key"].startswith("case:"):
                by_id = {c.get("id"): c for c in cases if isinstance(c, dict)}
                base_rec = _integrity_baselines(task_dir).get(rec["key"][5:])
                cur = by_id.get(rec["key"][5:])
                if base_rec is not None and cur is not None:
                    added = {d for cls, d in weakening_findings(base_rec["case_def"], _canonical_case(cur)) if cls == "knob-added"}
                    for tok, proofs in sorted(_selection_exempt(task_dir, cur, added).items()):
                        for pr in proofs:
                            val, rid = pr.rsplit(" ", 1)
                            print(f"INTEGRITY-SELECT-EXEMPT case:{rec['key'][5:]} {tok} {val} {rid}")
            print(f"INTEGRITY-ACCEPTED {rec['key']}")
        if pu_field is not None or any(r["key"].startswith("model-limit:") for r in recs):
            return cmd_build(argparse.Namespace(task_dir=args.task_dir))
        return 0

    findings = _integrity_state(task_dir, repo_root, cases, protected)
    if unavailable:
        findings.append((_CHECK_KEY, "protected-check-unavailable", unavailable,
                         hashlib.sha256(unavailable.encode("utf-8")).hexdigest()))
    open_f = _integrity_open(task_dir, findings)
    for key, cls, detail, _sha in open_f:
        print(f"INTEGRITY {key} {cls} {detail}")
    guard_line = _guard_edited_line(protected)
    if guard_line:
        print(guard_line)
    bases = _integrity_baselines(task_dir)
    if bases:
        first_d = min(bases.values(), key=_run_ts_key).get("drivers")
        if first_d and (task_dir / SNAPSHOT_DIR / first_d[:12]).is_dir():
            print(f"INTEGRITY-DRIVERS diff {task_dir.as_posix()}/{SNAPSHOT_DIR}/{first_d[:12]} {task_dir.as_posix()}")
        else:
            print("INTEGRITY-DRIVERS no snapshot")
        by_id = {c.get("id"): c for c in cases if isinstance(c, dict) and _hashable(c.get("id"))}
        changed = [
            cid for cid, rec in bases.items()
            if "drivers" in rec and cid in by_id and _drivers_differ(rec["drivers"], _driver_hash(by_id[cid], task_dir), by_id[cid], task_dir)
        ]
        if changed:
            print(f"INTEGRITY-DRIVERS-CHANGED {','.join(sorted(changed))}")
    return 3 if open_f else 0


def _guard_edited_line(protected: dict[str, str]) -> str:
    guard = [p for p in protected if p in _GUARD_PATHS]
    return f"GUARD-EDITED {' '.join(guard)}" if guard else ""


# =============================================================================
# Command: required
# =============================================================================

_BASE_TEXT = "--base / $LAIATH_VALIDATION_BASE / task.json base_commit / base_branch"
_BASE_NOTE = ""  # note/stop text of the last _resolve_required_base call (read by _protected_changes / cmd_required)
_BASE_NOTES_SEEN: set[str] = set()


def _resolve_required_base(args: argparse.Namespace, repo_root: Path, task_dir: Path) -> str | None:
    """Base commit precedence (task_base.resolve_base): --base > $LAIATH_VALIDATION_BASE >
    task.json base_commit > legacy git merge-base HEAD <base_branch>. Returns None if unresolvable.
    A notice/stop text prints once per distinct text per process and is kept in _BASE_NOTE."""
    global _BASE_NOTE
    r = task_base.resolve_base(repo_root, task_dir, getattr(args, "base", None))
    _BASE_NOTE = r.note
    if r.note and r.note not in _BASE_NOTES_SEEN:
        _BASE_NOTES_SEEN.add(r.note)
        print(f"validation_status: base: {r.note}", file=sys.stderr)
    return r.sha


class ChangedPathsError(Exception):
    """`git diff` against base failed (bad sha / shallow clone, etc.)."""


def _merge_base_or_base(repo_root: Path, base: str) -> str:
    """`git merge-base <base> HEAD`, so files a merged branch brought from the base are not "changed";
    falls back to `base` itself when no merge base exists (unrelated history, shallow clone, bad ref)."""
    rc, out, _ = _run_git_command(["merge-base", base, "HEAD"], cwd=repo_root)
    mb = out.strip() if rc == 0 else ""
    return mb or base


def _changed_paths(repo_root: Path, base: str, deps: list[str], deps_exclude: list[str]) -> list[str]:
    """Files changed vs base, tracked (incl. working tree) + untracked, deps-scoped.

    Raises ChangedPathsError (instead of silently treating it as "no
    changes") if the `git diff` against base fails — a diff error must never
    be read as EXEMPT."""
    specs = _pathspecs(deps, deps_exclude)

    changed: list[str] = []
    rc, out, err = _run_git_command(
        ["diff", "--name-only", _merge_base_or_base(repo_root, base), "--"] + specs, cwd=repo_root
    )
    if rc != 0:
        raise ChangedPathsError(err.strip() or f"git diff exited {rc}")
    changed.extend(l for l in out.splitlines() if l.strip())

    rc, status_out, _ = _run_git_command(
        ["status", "--porcelain", "--untracked-files=all", "--"] + specs, cwd=repo_root
    )
    if rc == 0:
        changed.extend(line[3:] for line in status_out.splitlines() if line.startswith("??"))

    return sorted(set(changed))


def _rename_only(repo_root: Path, base: str, specs: list[str], frm: str, to: str) -> tuple[int, int, list[str]]:
    """Is the dep-set diff vs `base` a case-preserving, directional `frm`->`to` token rename only?

    Returns (n_lines, n_files, problems); any problem fails the check (at most 10 are returned). Recomputed from git
    at call time, nothing a log or a declaration claims is trusted (plan.md 18.2, C-MAINT). Lines are paired by
    position inside each `-U0` hunk."""
    problems: list[str] = []

    def add(problem: str) -> None:
        if problem not in problems:
            problems.append(problem)

    token = re.compile(re.escape(frm), re.IGNORECASE)

    def subst(text: str) -> str:
        def one(m: "re.Match[str]") -> str:
            t = m.group(0)
            if t == t.lower():
                return to
            if t == t.upper():
                return to.upper()
            if t[0].isupper() and t[1:] == t[1:].lower():
                return to.capitalize()
            raise ValueError(t)

        return token.sub(one, text)

    git = ["-c", "core.quotepath=off", "diff", "--no-ext-diff", "--no-textconv", "--no-color",
           "--src-prefix=a/", "--dst-prefix=b/", "--no-renames"]
    rc, patch, err = _run_git_command(git + ["-U0", base, "--"] + specs, cwd=repo_root)
    if rc != 0:
        return 0, 0, [f"git diff failed: {err.strip() or rc}"]
    rc, numstat, err = _run_git_command(git + ["--numstat", base, "--"] + specs, cwd=repo_root)
    if rc != 0:
        return 0, 0, [f"git diff --numstat failed: {err.strip() or rc}"]
    rc, status_out, _ = _run_git_command(
        ["-c", "core.quotepath=off", "status", "--porcelain", "--untracked-files=all", "--"] + specs, cwd=repo_root
    )
    if rc == 0:
        for line in status_out.splitlines():
            if line.startswith("??"):
                add(f"untracked {line[3:]}")
    for line in numstat.split("\n"):
        cols = line.rstrip("\r").split("\t", 2)
        if len(cols) == 3 and cols[0] == "-" and cols[1] == "-":
            add(f"binary {cols[2]}")

    # Parse the patch by state: a `diff --git ` line starts a file, `@@` starts a hunk, and inside a hunk every
    # line is content whatever its prefix (a removed `-- x` line is content, not a header).
    files: dict[str, dict[str, Any]] = {}
    path = ""
    cur: dict[str, Any] | None = None
    hunk: tuple[list[str], list[str]] | None = None
    for line in patch.split("\n"):
        line = line.rstrip("\r")
        if line.startswith("diff --git "):
            rest = line[len("diff --git a/"):]
            path = rest[: (len(rest) - 3) // 2]  # `a/<p> b/<p>` with --no-renames: both halves are the same path
            cur = files.setdefault(path, {"hunks": [], "kind": "M", "mode": None})
            hunk = None
        elif cur is None:
            continue
        elif line.startswith("@@"):  # content lines carry a -/+/\ prefix, so this is always a hunk header
            hunk = ([], [])
            cur["hunks"].append(hunk)
        elif hunk is None:
            if line.startswith(("old mode ", "new mode ")):
                add(f"mode {path}")
            elif line.startswith("deleted file mode "):
                cur["kind"], cur["mode"] = "D", line.rsplit(" ", 1)[1]
            elif line.startswith("new file mode "):
                cur["kind"], cur["mode"] = "A", line.rsplit(" ", 1)[1]
        elif line.startswith("\\"):
            continue  # `\ No newline at end of file`
        elif line.startswith("-"):
            hunk[0].append(line[1:])
        elif line.startswith("+"):
            hunk[1].append(line[1:])

    def safe(text: str, where: str) -> str | None:
        try:
            return subst(text)
        except ValueError:
            add(f"mixed-case {where}")
            return None

    # Groups to pair: (key, minus lines, plus lines, is a D/A pair). A D/A pair (a file move) is one hunk pairing of
    # the deleted file's lines with the added file's lines.
    groups: list[tuple[str, list[str], list[str], bool]] = []
    added = {k for k, f in files.items() if f["kind"] == "A"}
    mapped: dict[str, str] = {}
    for path, f in files.items():
        if f["kind"] == "M":
            groups.extend((path, h[0], h[1], False) for h in f["hunks"])
        elif f["kind"] == "D":
            new_path = safe(path, path)
            if new_path is None or new_path not in added or new_path in mapped:
                add(f"path {path}")
            else:
                mapped[new_path] = path
    for new_path in sorted(added):
        old_path = mapped.get(new_path)
        if old_path is None:
            add(f"path {new_path}")
            continue
        if files[old_path]["mode"] != files[new_path]["mode"]:
            add(f"mode {new_path}")
        groups.append((
            new_path,
            [l for h in files[old_path]["hunks"] for l in h[0]],
            [l for h in files[new_path]["hunks"] for l in h[1]],
            True,
        ))

    n_lines = 0
    paired_files: set[str] = set()
    for key, minus, plus, moved in groups:
        if len(minus) != len(plus):
            add(f"lines {key}")
            continue
        for a, b in zip(minus, plus):
            if a == b and moved:
                continue  # a moved file's unchanged line
            renamed = safe(a, key)
            if (renamed is None or a == b or renamed != b
                    or len(token.findall(b)) >= len(token.findall(a))):
                add(f"lines {key}")
                continue
            n_lines += 1
            paired_files.add(key)
    if n_lines == 0:
        add("no-lines")
    return n_lines, len(paired_files), problems[:10]


def cmd_required(args: argparse.Namespace) -> int:
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)

    if task_dir.is_dir() and (task_dir / TESTSET_FILE).is_file():
        print(f"PRESENT {task_dir / TESTSET_FILE}")
        return 0

    if task_dir.is_dir() and _is_light_task_without_testset(task_dir):
        print(f"EXEMPT: light task {task_dir.name} has no testset by design")
        return 0

    base = _resolve_required_base(args, repo_root, task_dir)
    if base is None:
        why = _BASE_NOTE if _BASE_NOTE.startswith("BASE-STOP") else f"{_BASE_TEXT} all absent"
        print(
            f"MISSING: no {TESTSET_FILE} in {task_dir} and base commit is unresolvable ({why})",
            file=sys.stderr,
        )
        return 3

    try:
        changed = _changed_paths(repo_root, base, REQUIRED_DEFAULT_DEPS, REQUIRED_DEFAULT_DEPS_EXCLUDE)
    except ChangedPathsError as e:
        print(f"MISSING: git diff vs {base} failed: {e}", file=sys.stderr)
        return 3
    if not changed:
        print(f"EXEMPT: no dependency changes vs {base}")
        return 0

    maint_file = task_dir / MAINT_RENAME_FILE
    if maint_file.is_file():
        yaml = _import_yaml()

        def invalid(why: str) -> int:
            print(f"MISSING: {maint_file} invalid: {why}", file=sys.stderr)
            return 3

        try:
            decl = yaml.safe_load(maint_file.read_text(encoding="utf-8"))
        except (yaml.YAMLError, OSError, UnicodeDecodeError) as e:
            return invalid(f"unreadable: {' '.join(str(e).split())}")
        if not isinstance(decl, dict):
            return invalid("not a mapping")
        for key in ("from", "to", "decision"):
            if not isinstance(decl.get(key), str):
                return invalid(f"`{key}` missing or not a string")
        frm, to, decision = decl["from"], decl["to"], decl["decision"]
        if not (re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", frm) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", to)):
            return invalid("`from`/`to` must match [A-Za-z][A-Za-z0-9_]*")
        if frm != frm.lower() or to != to.lower():
            return invalid("`from`/`to` must be lower case")
        if frm == to:
            return invalid("`from` equals `to`")
        if not re.fullmatch(r"d-[a-z0-9-]+", decision):
            return invalid("`decision` must match d-[a-z0-9-]+")
        n_lines, n_files, problems = _rename_only(
            repo_root, base, _pathspecs(REQUIRED_DEFAULT_DEPS, REQUIRED_DEFAULT_DEPS_EXCLUDE), frm, to
        )
        if problems:
            print(
                f"MISSING: {maint_file} declares {frm}->{to} but the diff vs {base} is not rename-only",
                file=sys.stderr,
            )
            for p in problems:
                print(f"  {p}", file=sys.stderr)
            return 3
        print(f"MAINT: rename-only {frm}->{to}: {n_lines} lines in {n_files} files vs {base} (decision {decision})")
        return 0

    print(
        f"MISSING: dependency changes vs {base} but no {TESTSET_FILE} in {task_dir}",
        file=sys.stderr,
    )
    for p in changed[:10]:
        print(f"  {p}", file=sys.stderr)
    return 3


def cmd_base(args: argparse.Namespace) -> int:
    """Print the resolved validation base sha (stdout); source + note on stderr; exit 3 when unresolvable."""
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    r = task_base.resolve_base(repo_root, task_dir, args.base)
    print(f"base: source={r.source}", file=sys.stderr)
    if r.note:
        print(f"base: {r.note}", file=sys.stderr)
    if not r.sha:
        return 3
    print(r.sha)
    return 0


# =============================================================================
# Commands: impact / promote (R12)
# =============================================================================

def _entries_by_id(status: dict) -> dict[str, dict]:
    return {
        e["id"]: e
        for slugs in status["taxonomy"].values()
        for entries in slugs.values()
        for e in entries
    }


def _valid_pending(
    task_dir: Path, repo_root: Path, testset: object, tree: str, key: str | None = "current",
) -> list[dict]:
    """Pending records whose tree equals `tree` on their case's paths (original order).

    `key` also requires the record's def_hash / drivers to equal the case's "current" key,
    its "promoted" key, or (None) nothing; a part the record lacks is not checked."""
    cases = {
        c.get("id"): c for c in (testset.get("cases") or [])
        if isinstance(c, dict) and _hashable(c.get("id"))
    } if isinstance(testset, dict) else {}
    valid = []
    committed_runs = _read_runs(task_dir) if key == "promoted" else []
    for r in _read_runs(task_dir, PENDING_FILE):
        case = cases.get(r.get("case"))
        if case is None or not r.get("tree"):
            continue
        if key:
            want = (_promoted_key(task_dir, case, committed_runs) if key == "promoted"
                    else _case_key(case, task_dir))
            if want is not None and (
                ("def_hash" in want and r.get("def_hash") and r["def_hash"] != want["def_hash"])
                or ("drivers" in want and "drivers" in r and _drivers_differ(r["drivers"], want["drivers"], case, task_dir))
            ):
                continue
        specs = _pathspecs(*_case_deps(case, testset))
        if _tree_diff(repo_root, r["tree"], tree, specs, rs=_case_rs_mode(case), gpu=_gpu_pins(case),
                      case=case, task_dir=task_dir)[0] == 0:
            valid.append(r)
    return valid


def _perf_pid(pid: object) -> bool:
    return perf_pid(pid)


# A case at or above this estimate (minutes) is "heavy": the fix loop defers it like a perf case.
HEAVY_EST_MIN = 20


def _heavy_case(entry: dict) -> bool:
    """Deferred from `--stale` while the fix loop is open: perf pid, `cost: heavy`, or est_min >= HEAVY_EST_MIN."""
    est = entry.get("est_min")
    return (
        _perf_pid(entry.get("pid"))
        or entry.get("cost") == "heavy"
        or (isinstance(est, (int, float)) and not isinstance(est, bool) and est >= HEAVY_EST_MIN)
    )


def _run_once_case(entry: dict) -> bool:
    """HG-037: a heavy case runs once (validation-and-fix-loop.md § Heavy cases run once); a perf pid alone is not run-once."""
    est = entry.get("est_min")
    return entry.get("cost") == "heavy" or (
        isinstance(est, (int, float)) and not isinstance(est, bool) and est >= HEAVY_EST_MIN
    )


def _prep_pass(task_dir: Path, case: dict) -> dict | None:
    """C-ONESHOT: the newest non-at_base PASS record of a prep case at its CURRENT def_hash / drivers, from the
    committed runs, the pending file and the promote history file (a phase-A prep PASS is a pending record that the
    next promote drops into history as other-tree); a code commit touching `deps` never invalidates it. None = no PASS."""
    cid = case.get("id")
    key = _case_key(case, task_dir)
    best: dict | None = None
    for name in (RUNS_FILE, PENDING_FILE, PENDING_HISTORY_FILE):
        for r in _read_runs(task_dir, name):
            if r.get("case") != cid or r.get("at_base") or r.get("outcome") != "PASS":
                continue
            if r.get("def_hash") and key.get("def_hash") and r["def_hash"] != key["def_hash"]:
                continue
            if "drivers" in r and "drivers" in key and _drivers_differ(r["drivers"], key["drivers"], case, task_dir):
                continue
            if best is None or _run_ts_key(r) >= _run_ts_key(best):
                best = r
    return best


def _case_tier(d: dict) -> str:
    """prep / tier0 / tier1 / tier2 of a testset case or a status entry (legacy `smoke`/`full`/absent read through `_heavy_case`)."""
    if d.get("tier") == "prep":
        return "prep"
    if is_tier0(d):
        return "tier0"
    if d.get("tier") in ("tier1", "tier2"):
        return d["tier"]
    pid = d.get("pid") or (d.get("provenance") or {}).get("pid", "")
    return "tier2" if _heavy_case({**d, "pid": pid}) else "tier1"


def _impact(task_dir: Path, repo_root: Path, testset: object, targets: list[str]) -> tuple[dict, str]:
    """(impact dict, snapshot tree); tree is "" when git cannot snapshot."""
    tree = _snapshot(repo_root, _all_specs(testset))
    if not tree:
        return {}, ""
    committed = _entries_by_id(_compute_status(task_dir, repo_root, testset, credit_pending=False))
    on_tree = _entries_by_id(_compute_status(task_dir, repo_root, testset, ref=tree))
    working = _entries_by_id(_verify_status(task_dir, repo_root, testset, tree))

    by_id = {
        c.get("id"): c for c in (testset.get("cases") or []) if isinstance(c, dict)
    } if isinstance(testset, dict) else {}
    # A last-PASS case already stale in the committed view is
    # still affected when the uncommitted edit touches its deps: the fix must re-run it.
    affected = [
        cid for cid, e in committed.items()
        if e.get("last_outcome") == "PASS" and on_tree[cid]["state"] != "fresh"
        and (e["state"] == "fresh"
             or (cid in by_id and _scope_dirty(repo_root, by_id[cid], testset, tree)))
    ]
    # Affected cases that were already FAIL/INCONCLUSIVE (or never run) are not required for
    # promote; `run --remaining` handles them after the commit.
    # A target with no record at all, committed or pending (its tier has not reached it yet,
    # e.g. a review FIX brief naming a tier1 case before tier0 ran), gets no fix-verify run,
    # pulls in no `after:` prerequisites and does not block promote: the fix is proven by its
    # loop Build+ULT rows + code gate, and the case runs in its own tier sweep after the commit.
    unstarted = [t for t in targets if working[t]["state"] == "not_run"]
    # A target's `after:` prerequisites (transitively) that last PASSed and are not fresh are
    # affected too: promote and the gate need them fresh+PASS.
    # Post-order, so each prerequisite precedes the cases that run after it.
    prereqs: list[str] = []
    seen = set(targets)

    def _visit(cid: str) -> None:
        for ref in by_id.get(cid, {}).get("after") or []:
            if ref in working and ref not in seen:
                seen.add(ref)
                _visit(ref)
                prereqs.append(ref)

    for t in targets:
        if t not in unstarted:
            _visit(t)
    # "Last PASSed" is read from the committed view: a prerequisite that FAILs in this fix's
    # regression sweep stays required (it is a regression, not a dropped case).
    affected += [
        r for r in prereqs if r not in affected and r in committed
        and committed[r].get("last_outcome") == "PASS"
        and not (working[r]["state"] == "fresh" and working[r].get("last_outcome") == "PASS")
    ]
    failing_targets = [
        t for t in targets
        if t not in unstarted
        and (not (working[t]["state"] == "fresh" and working[t].get("last_outcome") == "PASS")
             or working[t].get("carried"))
    ]
    model_limit = {
        cid: _ml_evidence(working[cid]) for cid in dict.fromkeys(targets + affected)
        if working[cid].get("fail_final") and working[cid].get("model_limit")
    }
    fail_final = [
        cid for cid in dict.fromkeys(targets + affected)
        if working[cid].get("fail_final") and cid not in model_limit
    ]
    to_run = [
        cid for cid in dict.fromkeys(targets + affected)
        if cid not in fail_final and cid not in unstarted
        and (cid in failing_targets or working[cid]["state"] != "fresh"
             or (working[cid].get("last_outcome") == "PASS"
                 and (working[cid].get("fresh_pass_count") or 0) < (working[cid].get("passes_needed") or 1)))
    ]
    fresh = {
        cid: working[cid].get("fresh_pass_count") or 0
        for cid in dict.fromkeys(targets + affected)
        if cid not in to_run and working[cid]["state"] == "fresh"
        and working[cid].get("last_outcome") == "PASS"
    }
    # Heavy cases (perf pid, `cost: heavy`, est_min >= HEAVY_EST_MIN) affected but not targeted
    # are deferred to the final sweep; tier0 cases are never deferred (skill §1 rule 9).
    deferred = [
        cid for cid in to_run
        if cid not in targets and not is_tier0(committed[cid]) and _heavy_case(committed[cid])
    ]
    to_run = [cid for cid in to_run if cid not in deferred]
    to_run.sort(key=lambda cid: not is_tier0(committed[cid]))  # stable: tier0 first
    regressions = [
        cid for cid, e in committed.items()
        if (cid in affected or (e["state"] == "fresh" and e.get("last_outcome") == "PASS"))
        and working[cid]["state"] == "fresh" and working[cid].get("last_outcome") != "PASS"
    ]
    # plan.md §K12: a case of an unimplemented WP takes no part in these verdicts (its early
    # records stay on file); a WP-pending target is reported apart, like UNSTARTED.
    wp_pending = _wp_pending(task_dir, list(by_id.values()))
    named = set(targets + affected + to_run + failing_targets + regressions + fail_final)
    if wp_pending:
        affected, to_run, failing_targets, regressions, fail_final = (
            [c for c in xs if c not in wp_pending]
            for xs in (affected, to_run, failing_targets, regressions, fail_final)
        )
    out = {
        "base": _live_head(repo_root), "tree": tree, "targeted": targets,
        "affected": affected, "to_run": to_run, "deferred": deferred, "regressions": regressions,
        "failing_targets": failing_targets, "fresh": fresh, "fail_final": fail_final,
        "model_limit": {c: v for c, v in model_limit.items() if c not in wp_pending},
        "unstarted": unstarted,
        "wp_pending": {c: v for c, v in wp_pending.items() if c in named},
    }
    # C-SKIP route: a former PASS whose re-run self-skipped is named apart from a code regression.
    env_skipped = {
        cid: working[cid].get("skip_reason") or ""
        for cid in regressions
        if working[cid].get("inconclusive_reason") == "env-skipped"
    }
    if env_skipped:
        out["env_skipped"] = env_skipped
    return out, tree


def _impact_setup(args: argparse.Namespace) -> tuple[Path, Path, object, list[str]] | None:
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return None
    if _require_testset_file(task_dir) is None:
        return None
    testset = _load_testset(task_dir)
    targets = [t.strip() for t in (args.target or "").split(",") if t.strip()]
    known = {c.get("id") for c in (testset.get("cases") or [])} if isinstance(testset, dict) else set()
    unknown = [t for t in targets if t not in known]
    if unknown:
        print(f"validation_status: unknown --target case id(s): {', '.join(unknown)}", file=sys.stderr)
        return None
    return repo_root, task_dir, testset, targets


def cmd_impact(args: argparse.Namespace) -> int:
    """Read-only: name the cases an uncommitted change must re-run."""
    setup = _impact_setup(args)
    if setup is None:
        return 1
    repo_root, task_dir, testset, targets = setup
    impact, tree = _impact(task_dir, repo_root, testset, targets)
    if not tree:
        print("validation_status: could not snapshot the working tree", file=sys.stderr)
        return 1
    print(f"IMPACT {json.dumps(impact, ensure_ascii=False)}")
    for cid, n in impact["fresh"].items():
        print(f"SKIP-FRESH {cid} passes={n}")
    head12 = str(impact.get("base") or "")[:12]
    for cid in impact["fail_final"]:
        print(f"FAIL-FINAL {cid}")
        print(_fail_final_next(cid, _last_log(task_dir, cid), head12))
    for cid, ev in impact.get("model_limit", {}).items():
        print(f"MODEL-LIMIT {cid} evidence={ev}")
    for cid in impact["unstarted"]:
        print(f"UNSTARTED {cid} (no record yet: no fix-verify, runs in its tier sweep)")
    for cid, wps in impact["wp_pending"].items():
        print(f"UNSTARTED-WP {cid} {','.join(wps)} (WP not implemented: no fix-verify, not required by promote)")
    for cid in impact["to_run"]:
        print(f"run: python .laiath/scripts/validation_status.py run {args.task_dir} {cid}")
    for cid in impact["deferred"]:
        print(f"deferred: {cid} (tier2; runs in the final sweep: run {args.task_dir} --tier tier2)")
    return 0


def _write_keys(task_dir: Path, testset: object, before_runs: list[dict], ts: str) -> list[str]:
    """Write validation-keys.json: the current key of every case with a committed record.

    Returns the ids whose key differs from the promoted key before this promote."""
    after_runs = _read_runs(task_dir)
    cases = (
        [c for c in (testset.get("cases") or []) if isinstance(c, dict) and _hashable(c.get("id"))]
        if isinstance(testset, dict) else []
    )
    out: dict[str, dict] = {}
    changed: list[str] = []
    for case in cases:
        if _promoted_key(task_dir, case, after_runs) is None:
            continue
        out[case["id"]] = _case_key(case, task_dir)
    for cid, key in out.items():
        case = next(c for c in cases if c["id"] == cid)
        prev = _promoted_key(task_dir, case, before_runs)
        if prev is not None and prev.get("drivers") is not None:
            prev = {**prev, "drivers": _drivers_norm(prev["drivers"], case, task_dir)}
        if prev != key:
            changed.append(cid)
    tmp = task_dir / (KEYS_FILE + ".tmp")
    tmp.write_text(
        json.dumps({"schema": "validation-keys/v1", "promoted_at": ts, "cases": out}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(tmp, task_dir / KEYS_FILE)
    return changed


def cmd_promote(args: argparse.Namespace) -> int:
    """Move verified working-tree results into the committed status (exit 3 = gate not met)."""
    setup = _impact_setup(args)
    if setup is None:
        return 1
    repo_root, task_dir, testset, targets = setup
    impact, tree = _impact(task_dir, repo_root, testset, targets)
    if not tree:
        print("validation_status: could not snapshot the working tree", file=sys.stderr)
        return 1
    block_keys = ("failing_targets", "to_run", "regressions")
    blockers = {k: impact[k] for k in block_keys if impact[k]}
    if blockers:
        env_skipped = impact.get("env_skipped") or {}
        for k, ids in blockers.items():
            if k == "regressions":
                for cid in ids:
                    if cid in env_skipped:
                        print(f"ENV-SKIPPED {cid} reason={env_skipped[cid]}")
                ids = [cid for cid in ids if cid not in env_skipped]
            if ids:
                print(f"{k}: {', '.join(ids)}")
        print("validation_status: promote refused; nothing written", file=sys.stderr)
        return 3

    try:
        with _sweep_lock(task_dir) as held_:
            if held_ is None:
                raise sweep_state.LockTimeout(str(task_dir / sweep_state.LOCK_FILE))
            tree_valid = _valid_pending(task_dir, repo_root, testset, tree, key=None)
            valid = _valid_pending(task_dir, repo_root, testset, tree)
            newest: dict[str, tuple] = {}
            for r in _read_runs(task_dir):
                if r.get("at_base"):  # a base baseline never supersedes a pending HEAD run
                    continue
                k = _run_ts_key(r)
                if k > newest.get(r.get("case", ""), (-1,)):
                    newest[r.get("case", "")] = k
            superseded = [r for r in valid if _run_ts_key(r) < newest.get(r.get("case", ""), (-1,))]
            valid = [r for r in valid if r not in superseded]
            sup_ids = ", ".join(dict.fromkeys(r.get("case", "") for r in superseded)) or "-"
            stamp = datetime.now(timezone.utc).isoformat()
            before_runs = _read_runs(task_dir)
            try:
                pending = _read_runs(task_dir, PENDING_FILE)
                _anchor_baselines(task_dir, pending)
                dropped = [
                    {**r, "dropped_at": stamp,
                     "dropped_reason": "superseded" if r in superseded else ("other-key" if r in tree_valid else "other-tree")}
                    for r in pending if r not in valid
                ]
                if dropped:
                    with (task_dir / PENDING_HISTORY_FILE).open("a", encoding="utf-8") as f:
                        for d in dropped:
                            f.write(json.dumps(d, ensure_ascii=False) + "\n")
                _canon = lambda r: json.dumps({k: v for k, v in r.items() if k != "promoted_at"}, sort_keys=True)
                done = {_canon(r) for r in before_runs}
                to_append = [r for r in valid if _canon(r) not in done]
                if to_append:
                    with (task_dir / RUNS_FILE).open("a", encoding="utf-8") as f:
                        for r in to_append:
                            f.write(json.dumps({**r, "promoted_at": stamp}, ensure_ascii=False) + "\n")
                key_changed = _write_keys(task_dir, testset, before_runs, stamp)
                for name in (PENDING_FILE, VERIFY_STATUS_FILE):
                    (task_dir / name).unlink(missing_ok=True)
                status = _compute_status(task_dir, repo_root, testset, ref=tree)
                _st_tmp = task_dir / (STATUS_FILE + ".tmp")
                _st_tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(_st_tmp, task_dir / STATUS_FILE)  # tmp + replace: a reader never sees a torn file
            except OSError as exc:
                print(f"validation_status: promote failed: {exc}", file=sys.stderr)
                return 1
    except sweep_state.LockTimeout as e_:
        print(f"LOCK-TIMEOUT {e_}", file=sys.stderr)
        return 6
    if impact["unstarted"]:
        print(f"UNSTARTED {', '.join(impact['unstarted'])} not verified by this promote (no record yet; runs in its tier sweep)")
    for cid, wps in impact["wp_pending"].items():
        print(f"UNSTARTED-WP {cid} {','.join(wps)} not verified by this promote (WP not implemented)")
    if impact["deferred"]:
        print(f"DEFERRED-PERF {', '.join(impact['deferred'])} stale in the committed view; gate_ready stays false until the full pass runs them")
    if status["summary"].get("carried"):
        print(f"CARRIED-PASS {','.join(status['summary']['carried'])} (last PASS kept by a driver:<id> path-unchanged accept)")
    print(
        f"PROMOTED {len(valid)} records (targeted: {', '.join(impact['targeted']) or '-'}, "
        f"affected: {', '.join(impact['affected']) or '-'}) skipped {len(superseded)} superseded ({sup_ids}) -- commit your change now (status files are local; records are keyed by tree)"
    )
    print(f"PROMOTED-KEYS {', '.join(key_changed) or '-'}")
    return 0


# =============================================================================
# Per-box claimability view (the JOIN line of a sweep exit)
# =============================================================================

def _sweep_claimable(task_dir: Path, state: dict, box_map: dict) -> dict[str, bool]:
    """One flag per box of the task: would `next_claim` give that box a case of the open round (read-only)."""
    rnd = sweep_state.open_round(state)
    flags = {b: False for b in box_map}
    if rnd is None:
        return flags
    try:
        testset = _load_testset(task_dir)
    except Exception:  # noqa: BLE001 - a broken testset only drops the policy filter
        testset = None
    cases = {c.get("id"): c for c in ((testset or {}).get("cases") or []) if isinstance(c, dict)}         if isinstance(testset, dict) else {}
    after_map = {cid: list(c.get("after") or []) for cid, c in cases.items()}
    local_ids = {cid for cid, c in cases.items() if c.get("machine") == "local"}

    def _alive(pid, _start) -> bool:
        return bool(pid) and _pid_alive(int(pid))

    for name, ent in box_map.items():
        role_ = sweep_state.role(name)
        ident = None
        if role_ != sweep_state.PRIMARY:
            try:
                ident = _box_identity("gpu", (ent or {}).get("LAIATH_GPU_EXEC"), None, "", task_dir)
            except Exception:  # noqa: BLE001
                ident = None

        def _allowed(cid: str, _id=ident, _r=role_, _n=name) -> bool:
            if _r == sweep_state.PRIMARY or _id is None or cid not in cases:
                return True
            _ra = _case_ra_ids(cases[cid])
            if _ra and _ra_unmet(task_dir, _ra, box=_n):
                return False
            pid = (cases[cid].get("provenance") or {}).get("pid", "")
            return _box_allowed({"box": _id}, _box_policy(cases[cid], pid), task_dir)  # HG-018: a record, like the sweep's my_box

        cid, verdict = sweep_state.next_claim(copy.deepcopy(rnd), name, role_, _allowed, local_ids, after_map, _alive)
        flags[name] = bool(cid) and verdict in ("claim", "released")
    return flags


# =============================================================================
# Command: lint
# =============================================================================

def cmd_skipcheck(args: argparse.Namespace) -> int:
    """C-SKIP: `skipcheck <log> [--skip <re>]`; exit 3 = the log shows a self-skip, 0 = none, 2 = unreadable."""
    try:
        text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"validation_status: skipcheck: cannot read {args.log}: {exc}", file=sys.stderr)
        return 2
    reason = _self_skip_reason(text, args.skip)
    if reason:
        print(f"SELF-SKIP reason={reason}")
        return 3
    print("NO-SKIP")
    return 0


def _is_epic_parent_without_testset(task_dir: Path) -> bool:
    """plan.md E-1/RT-32: an epic parent (scope.json `roadmap` with >= 2 stages, task.json without `parent`)
    dispatches no implement and has no testset; lint has nothing to check there."""
    if (task_dir / TESTSET_FILE).is_file():
        return False
    try:
        scope = json.loads((task_dir / "scope" / "scope.json").read_text(encoding="utf-8"))
        task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    roadmap = scope.get("roadmap") if isinstance(scope, dict) else None
    return isinstance(roadmap, list) and len(roadmap) >= 2 and isinstance(task, dict) and not task.get("parent")


def _is_light_task_without_testset(task_dir: Path) -> bool:
    """A light task (task.json `meta.task_type` in task_types.LIGHT: debug, doc, experiment, general) has no testset by
    design, so lint has nothing to check. An untyped or heavy task without a testset stays fail-closed (lint exits 1)."""
    if (task_dir / TESTSET_FILE).exists():
        return False
    import task_types
    return task_types.is_light(task_types.task_type(task_dir))


def cmd_lint(args: argparse.Namespace) -> int:
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return 1

    if _is_epic_parent_without_testset(task_dir):
        print(f"validation_status: epic parent {task_dir.name} has no {TESTSET_FILE} (stages own testsets); nothing to lint")
        return 0
    if _is_light_task_without_testset(task_dir):
        print(f"validation_status: light task {task_dir.name} has no {TESTSET_FILE} (no testset by design); nothing to lint")
        return 0
    if _require_testset_file(task_dir) is None:
        return 1
    testset = _load_testset(task_dir)

    errors, warnings = lint_testset(testset, task_dir=task_dir)
    for rid, cid, msg in errors:
        print(f"[TESTSET LINT] error {rid} {cid}: {msg}")
    for rid, cid, msg in warnings:
        print(f"[TESTSET LINT] warning {rid} {cid}: {msg}")
    _rows, ra_errs = _ra_load(task_dir)  # R1-rework-10: an unwrapped GPU launch in an RA row is a lint error too
    launch_errs = [e for e in ra_errs if " ra-launch-unwrapped" in e]
    for e in launch_errs:
        print(f"[TESTSET LINT] error {e.split()[0]} -: {e.split(' ', 1)[1]}")
    return 1 if errors or launch_errs else 0


# =============================================================================
# Command: run
# =============================================================================

def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill `proc` and its descendants (best effort), then reap it."""
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


# -----------------------------------------------------------------------------
# GPU target loss: detection, bounded inline recovery, infra.json (plan.md A1-A12)
# -----------------------------------------------------------------------------

INFRA_FILE = "infra.json"


def _infra_file() -> str:
    """Per-box infra state file (RT-4/RT-19): the primary keeps `infra.json`."""
    return sweep_state.marker_names(_my_box())["infra"]
_TARGET_RE = re.compile(
    r"^TARGET (ok|container-exited|container-missing|host-unreachable)(?: uptime_s=(\d+))?(?: detail=(.*))?$",
    re.MULTILINE)
_ENSURE_RE = re.compile(r"^ENSURE (?:ok (noop|started|created)|fail (\S+)(?: (.*))?)$", re.MULTILINE)


_COTENANT_ABORT_RE = re.compile(r"^BOX_GUARD_ABORT reason=cotenant\b", re.MULTILINE)
_REAPED_RE = re.compile(r"^ENSURE ok reaped n=(\d+)\s*$", re.MULTILINE)


def _parse_target_line(text: str) -> tuple[str, int | None, str] | None:
    """Last `TARGET <kind> [uptime_s=N] [detail=...]` line of `text`: (kind, uptime_s, detail)."""
    ms = list(_TARGET_RE.finditer((text or "").replace("\r", "")))
    if not ms:
        return None
    m = ms[-1]
    return m.group(1), (int(m.group(2)) if m.group(2) else None), (m.group(3) or "").strip()


_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_BOOT_RE = re.compile(r"^BOOT id=([0-9a-f-]{36})$", re.MULTILINE)
_BOOT_EV_RE = re.compile(r"^BOOT_EV (journal|last|error) (.*)$", re.MULTILINE)


def _parse_boot(text: str) -> tuple[str | None, list[tuple[str, str]]]:
    """(last `BOOT id=<uuid>` or None, [(kind, raw) for each `BOOT_EV <journal|last|error> ...` line])."""
    t = (text or "").replace("\r", "")
    ids = _BOOT_RE.findall(t)
    return (ids[-1] if ids else None), [(m.group(1), m.group(2).rstrip()) for m in _BOOT_EV_RE.finditer(t)]


_JTS_RE = re.compile(r"^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:[.,]\d+)?(Z|[+-]\d\d:?\d\d)?$")
_SUDO_RE = re.compile(r"^(\S+)\s+\S+\s+sudo(?:\[\d+\])?:\s+(\S+)\s+:\s+(.*)$")
_LOGIND_RE = re.compile(r"^(\S+)\s+\S+\s+systemd-logind(?:\[\d+\])?:\s+System is (?:rebooting|powering down)")
_LAST_RE = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+\w{3} (\w{3})\s+(\d+) (\d\d:\d\d:\d\d) (\d{4})\s*(.*)$")
_MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
_REBOOT_PROGS = {"reboot", "poweroff", "halt", "shutdown", "kexec"}
_REBOOT_VERBS = {"reboot", "poweroff", "halt", "kexec"}


def _journal_ts(ts: str) -> tuple[str | None, datetime | None]:
    """short-iso timestamp -> (UTC `...Z`, None when there is no offset; naive box-local wall time)."""
    m = _JTS_RE.match(ts or "")
    if not m:
        return None, None
    try:
        wall = datetime(*(int(g) for g in m.groups()[:6]))
    except ValueError:
        return None, None
    off = m.group(7)
    if off is None:
        return None, wall
    if off == "Z":
        delta = timedelta(0)
    else:
        digits = off[1:].replace(":", "")
        delta = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
        if off[0] == "-":
            delta = -delta
    return (wall - delta).strftime("%Y-%m-%dT%H:%M:%SZ"), wall


def _is_reboot_command(cmd: str) -> bool:
    try:
        toks = shlex.split(cmd)
    except ValueError:
        toks = cmd.split()
    if not toks:
        return False
    prog = toks[0].rsplit("/", 1)[-1]
    if prog in _REBOOT_PROGS:
        return True
    if prog == "systemctl":
        verbs = [t for t in toks[1:] if not t.startswith("-")]
        return bool(verbs) and verbs[0] in _REBOOT_VERBS
    return False


def _last_sessions(ev: list[tuple[str, str]], user: str, tty: str) -> list[tuple[datetime, datetime | None, str, bool]]:
    """`last -w -i -F` sessions of user+tty: (login, logout, from, ended_by_crash_or_down); still-logged-in lines are dropped."""
    out = []
    for kind, raw in ev:
        if kind != "last":
            continue
        m = _LAST_RE.match(raw.strip())
        if not m or m.group(1) != user or m.group(2) != tty:
            continue
        rest = m.group(8)
        if "still logged in" in rest or m.group(4) not in _MONTHS:
            continue
        try:
            login = datetime.strptime(
                f"{m.group(7)}-{_MONTHS[m.group(4)]:02d}-{int(m.group(5)):02d} {m.group(6)}", "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        logout, crashed = None, False
        if re.match(r"^-\s+(crash|down)\b", rest):
            crashed = True
        else:
            lm = re.match(r"^-\s+\w{3} (\w{3})\s+(\d+) (\d\d:\d\d:\d\d) (\d{4})", rest)
            if not lm or lm.group(1) not in _MONTHS:
                continue
            try:
                logout = datetime.strptime(
                    f"{lm.group(4)}-{_MONTHS[lm.group(1)]:02d}-{int(lm.group(2)):02d} {lm.group(3)}", "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
        out.append((login, logout, m.group(3), crashed))
    return out


def _reboot_by(ev: list[tuple[str, str]]) -> dict:
    """Who rebooted the box, from the BOOT_EV lines (plan.md D-ORIG): {user, from, at, tty, command, basis},
    or {unreadable: reason}. `from` is never guessed: no covering `last` session -> None."""
    ev = ev or []
    sudo, logind, logind_seen = None, None, False
    for kind, raw in ev:
        if kind != "journal":
            continue
        m = _SUDO_RE.match(raw.strip())
        if m:
            fields = m.group(3)
            cm = re.search(r"COMMAND=(.*)$", fields)
            if cm and _is_reboot_command(cm.group(1).strip()):
                tm = re.search(r"TTY=([^\s;]+)", fields)
                at, wall = _journal_ts(m.group(1))
                sudo = {"user": m.group(2), "tty": tm.group(1) if tm else None,
                        "command": cm.group(1).strip(), "at": at, "wall": wall}
            continue
        lm = _LOGIND_RE.match(raw.strip())
        if lm:
            logind, logind_seen = _journal_ts(lm.group(1))[0], True
    if sudo:
        frm, basis = None, "journal"
        if sudo["wall"] and sudo["tty"]:
            cover = [x for x in _last_sessions(ev, sudo["user"], sudo["tty"])
                     if x[0] <= sudo["wall"] and (x[3] or (x[1] is not None and x[1] >= sudo["wall"]))]
            if cover:
                frm, basis = max(cover, key=lambda x: x[0])[2], "journal+last"
        return {"user": sudo["user"], "from": frm, "at": sudo["at"], "tty": sudo["tty"],
                "command": sudo["command"], "basis": basis}
    if logind_seen:
        return {"user": None, "from": None, "at": logind, "tty": None, "command": None, "basis": "logind"}
    errs = [r for k, r in ev if k == "error"]
    return {"unreadable": "; ".join(errs) if errs else "no reboot evidence lines"}  # 0..2 errors, `journal: ...` / `last: ...` or plain


def _boot_changed(tc: tuple | None) -> str | None:
    """New boot id when `tc`'s status output has a readable id that differs from a valid LAIATH_GPU_BOOT_ID."""
    base = os.environ.get("LAIATH_GPU_BOOT_ID", "")
    if tc is None or not _UUID_RE.match(base):
        return None
    new = _parse_boot(tc[3])[0]
    return new if new and _UUID_RE.match(new) and new != base else None


def _rebooted_fields(d: dict) -> str:
    rb = d.get("reboot_by") or {}
    old, new = d.get("boot_id_baseline"), d.get("boot_id")
    return (f"boot={(old or '?')[:8]}->{(new or '?')[:8]} by={rb.get('user') or '?'} "
            f"from={rb.get('from') or '?'} at={rb.get('at') or '?'}")


def _infra_host_rebooted(task_dir: Path, new_id: str | None, raw: str, uptime: int | None) -> str:
    """The one host-rebooted abort writer: infra.json `state: abort` (one atomic update), log, `INFRA host-rebooted`.
    Returns the infra log path (task-dir relative)."""
    base = os.environ.get("LAIATH_GPU_BOOT_ID") or None
    prev = _infra_read(task_dir) or {}
    since = (prev.get("since") if prev.get("state") not in (None, "ok") else None) or _infra_now()
    rb = _reboot_by(_parse_boot(raw)[1])
    detail = f"boot {(base or '?')[:8]} -> {(new_id or '?')[:8]}"
    log = _infra_write_log(task_dir, "infra", f"[validation_status] host-rebooted {detail}\n"
                           f"--- status output ---\n{raw}\n")
    d = _infra_update(task_dir, state="abort", kind="host-rebooted", abort_reason="host-rebooted", detail=detail,
                      boot_id=new_id, boot_id_baseline=base, host_uptime_s=uptime, reboot_by=rb,
                      detected_at=_infra_now(), since=since,
                      consecutive_failures=(prev.get("consecutive_failures") or 0) + 1, log=log)
    _infra_say(f"INFRA host-rebooted {_rebooted_fields(d)}")
    return log


def _abort_if_rebooted(task_dir: Path, tc: tuple | None) -> str | None:
    """Boot changed in this status result -> write the host-rebooted abort; returns its log path, else None."""
    new = _boot_changed(tc)
    if new is None:
        return None
    return _infra_host_rebooted(task_dir, new, tc[3], tc[1]) or "-"


def _parse_ensure_line(text: str) -> tuple[bool, str] | None:
    """Last `ENSURE ok <action>` / `ENSURE fail <reason>` line: (ok, action-or-reason)."""
    ms = list(_ENSURE_RE.finditer((text or "").replace("\r", "")))
    if not ms:
        return None
    m = ms[-1]
    return (True, m.group(1)) if m.group(1) else (False, m.group(2))


def _infra_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _infra_read(task_dir: Path) -> dict | None:
    try:
        d = json.loads((task_dir / _infra_file()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _infra_max() -> int:
    try:
        return max(1, int(os.environ.get("LAIATH_GPU_RECOVER_MAX", "2")))
    except ValueError:
        return 2


def _infra_update(task_dir: Path, **changes) -> dict:
    """Read-modify-write <task>/infra.json atomically (tmp + os.replace); returns the new doc."""
    doc = {
        "state": "ok", "kind": None, "detail": None, "host_uptime_s": None, "since": None,
        "updated": None, "consecutive_failures": 0, "recover_attempts": 0, "recover_max": _infra_max(),
        "recover_total": 0, "last_recover": None, "log": None, "abort_reason": None,
    }
    doc.update(_infra_read(task_dir) or {})
    doc.update(changes)
    doc["recover_max"] = _infra_max()
    doc["updated"] = _infra_now()
    fd, tmp_name = tempfile.mkstemp(dir=task_dir, prefix=_infra_file() + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(doc, indent=2, ensure_ascii=False))
        os.replace(tmp_name, task_dir / _infra_file())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return doc


def _infra_try_lock(fd: int) -> bool:
    """Non-blocking OS lock of byte 0 of fd; False when another process holds it."""
    try:
        if sys.platform == "win32":
            import msvcrt
            os.lseek(fd, 0, 0)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _infra_unlock(fd: int) -> None:
    with contextlib.suppress(OSError):
        if sys.platform == "win32":
            import msvcrt
            os.lseek(fd, 0, 0)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def _task_file_lock(path: Path, cap_s: float, poll_s: float = 1.0):
    """Cross-process OS lock on `path` (dropped by the OS when the holder dies; the content pid+ts is
    informational). Yields `waited` (bool), None past `cap_s` (the caller must not write)."""
    start = time.monotonic()
    waited = False
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT)
    try:
        while not _infra_try_lock(fd):
            if time.monotonic() - start > cap_s:
                yield None  # holder still alive past the cap
                return
            waited = True
            time.sleep(poll_s)
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 1)  # drop a longer previous holder's tail
            os.lseek(fd, 1, 0)  # byte 0 is the locked region on Windows: write after it
            os.write(fd, json.dumps({"pid": os.getpid(), "ts": _infra_now()}).encode("utf-8"))
        try:
            yield waited
        finally:
            _infra_unlock(fd)
    finally:
        os.close(fd)


def _infra_lock(task_dir: Path):
    """One RECOVER per task dir and box across processes: lock on <task>/infra.lock (`infra.<box>.lock`).
    Yields `waited`, None past the cap: caller must not run RECOVER."""
    path = task_dir / sweep_state.marker_names(_my_box())["infra_lock"]
    return _task_file_lock(path, _infra_max() * _recover_timeout() + 60)


_SWEEP_LOCK_CAP_S = 60.0


def _sweep_lock(task_dir: Path):
    """The task-wide `sweep-state.lock` (one acquire per critical section; not reentrant)."""
    return _task_file_lock(task_dir / sweep_state.LOCK_FILE, _SWEEP_LOCK_CAP_S, 0.05)


def _infra_clear(task_dir: Path) -> None:
    """A GPU sync / probe / exec succeeded: transition a non-ok infra.json back to ok."""
    d = _infra_read(task_dir)
    if d and d.get("state") != "ok":
        _infra_update(task_dir, state="ok", kind=None, detail=None, host_uptime_s=None, since=None,
                      consecutive_failures=0, recover_attempts=0, abort_reason=None)
        lr = d.get("last_recover")
        if isinstance(lr, dict):
            _infra_update(task_dir, last_recover={**lr, "pid": None})


def _infra_say(msg: str) -> None:
    print(msg, flush=True)


_BOX_FAULT_REASONS = {"target-down", "infra-interrupted", "stamp-changed", "remote-stale", "no-gpu", "no-gpu-exec"}


def _box_fault(outcome: str | None, inconclusive_reason: str | None) -> bool:
    """True when an INCONCLUSIVE comes from the box (not the case): a secondary hands such a case back."""
    r = inconclusive_reason or ""
    return outcome == "INCONCLUSIVE" and (r in _BOX_FAULT_REASONS or r.startswith("machine-error"))


def _infra_abort_line(task_dir: Path) -> str:
    d = _infra_read(task_dir) or {}
    box = _my_box()
    line = (f"INFRA-ABORT{f' box={box}' if box else ''} {d.get('abort_reason')} since={d.get('since')} "
            f"failures={d.get('consecutive_failures')} log={d.get('log') or '-'}")
    return f"{line} {_rebooted_fields(d)}" if d.get("kind") == "host-rebooted" else line


def _infra_refuse_if_abort(task_dir: Path) -> bool:
    """Entry refusal: infra.json `state: abort` -> print the INFRA-ABORT line, caller exits 8."""
    d = _infra_read(task_dir)
    if d and d.get("state") == "abort":
        _infra_say(_infra_abort_line(task_dir))
        return True
    return False


def _target_check(track: bool = True) -> tuple[str, int | None, str, str] | None:
    """Run $LAIATH_GPU_STATUS (60 s cap); (kind, uptime_s, detail, raw output), None when unset/unparsable.
    The script's rc is ignored: only the TARGET line counts (plan.md A4). `track=False` (the liveness sampler
    thread) never registers the call as the detached worker's in-flight child, which names the case."""
    cmd = os.environ.get("LAIATH_GPU_STATUS")
    if not cmd:
        return None
    _rc, out = _run_shell(cmd, get_repo_root(), timeout=60, phase="probe" if track else None)
    p = _parse_target_line(out)
    return (p[0], p[1], p[2], out) if p else None


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        try:  # 5 s caps one `tasklist` (the machine writer's stand-by cadence); a timeout is "alive", never a latch
            r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, timeout=5)
        except subprocess.TimeoutExpired:
            return True
        return re.search(rf"\b{pid}\b", r.stdout or "") is not None
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _kill_pid_tree(pid: int) -> None:
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass


def _infra_write_log(task_dir: Path, prefix: str, text: str) -> str:
    runs_dir = task_dir / RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = runs_dir / f"{prefix}-{ts}.log"
    path.write_text(text, encoding="utf-8")
    return path.relative_to(task_dir).as_posix()


def _infra_observe(task_dir: Path, fail_out: str, tc: tuple | None) -> str:
    """Record a GPU infra failure. A down target -> state target-down (+ infra log); else sync-failed.
    Returns the infra log path (task-dir relative), '' when none was written."""
    prev = _infra_read(task_dir) or {}
    since = prev.get("since") if prev.get("state") not in (None, "ok") else None
    since = since or _infra_now()
    fails = (prev.get("consecutive_failures") or 0) + 1
    if tc is None or tc[0] == "ok":
        _infra_update(task_dir, state="sync-failed", kind="sync-failed", detail=None, since=since,
                      consecutive_failures=fails)
        return ""
    kind, uptime, detail, raw = tc
    log = _infra_write_log(task_dir, "infra", f"[validation_status] target {kind} detail={detail}\n"
                           f"--- failing output ---\n{fail_out}\n--- status output ---\n{raw}\n")
    _infra_update(task_dir, state="target-down", kind=kind, detail=detail, host_uptime_s=uptime,
                  since=since, consecutive_failures=fails, log=log)
    return log


def _recover_timeout() -> float:
    """Seconds a $LAIATH_GPU_RECOVER child may run: ensure budget + grace (default 420 + 60)."""
    try:
        budget = float(os.environ.get("RC_ENSURE_BUDGET_S", "420"))
    except ValueError:
        budget = 420.0
    try:
        grace = float(os.environ.get("LAIATH_GPU_RECOVER_GRACE_S", "60"))
    except ValueError:
        grace = 60.0
    return budget + grace


def _run_recover(task_dir: Path, repo_root: Path, cmd: str) -> tuple[int, str]:
    """Run $LAIATH_GPU_RECOVER in its own process group; its pid is persisted first (A12)."""
    bash = shutil.which("bash") or "bash"
    p = _popen_group([bash, "-c", cmd], phase="recover", cwd=repo_root, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, stdin=subprocess.DEVNULL)
    last = dict((_infra_read(task_dir) or {}).get("last_recover") or {})
    last["pid"] = p.pid
    _infra_update(task_dir, last_recover=last)
    try:
        out, _ = p.communicate(timeout=_recover_timeout())
        return p.returncode, out or ""
    except subprocess.TimeoutExpired:
        _kill_tree(p)
        try:
            out, _ = p.communicate(timeout=5)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            out = ""
        return 124, (out or "") + "\n[validation_status] recover timed out; process tree killed\n"
    finally:
        _popen_group_done("recover")


def _infra_recover(task_dir: Path, repo_root: Path, log: str, retry=None,
                   prior_state: str | None = None) -> tuple[str, str]:
    """Bounded recover loop (A10), entered with a down target already observed.

    retry() -> (ok, out) repeats the failed sync/probe (None: the caller re-runs itself).
    Returns (verdict, out): recovered | abort | not-target (status ok/unparsable after a failed retry)."""
    prior_kind = (_infra_read(task_dir) or {}).get("kind")
    with _infra_lock(task_dir) as waited:
        if waited is None:
            return "not-target", ""
        return _infra_recover_locked(task_dir, repo_root, log, retry, prior_state, waited, prior_kind)


def _infra_recover_locked(task_dir: Path, repo_root: Path, log: str, retry, prior_state, waited: bool, prior_kind=None):
    cmd = os.environ.get("LAIATH_GPU_RECOVER")
    mx = _infra_max()
    out = ""
    first = True  # we hold the lock: a live holder cannot exist, so a live last_recover.pid is an orphan (A12) when we saw "recovering" at entry or waited on the lock (a clean holder leaves pid None)
    if waited:
        d = _infra_read(task_dir) or {}
        if d.get("state") == "abort":
            return "abort", ""
        if d.get("state") == "ok":
            _infra_say(f"INFRA recovered kind={prior_kind} action=other-process attempt=0/{mx}")
            if retry is None:
                return "recovered", ""
            ok2, out = retry()
            if ok2:
                _infra_clear(task_dir)
                return "recovered", out
            tc = _target_check()
            if _abort_if_rebooted(task_dir, tc):
                return "abort", out
            if tc is None or tc[0] == "ok":
                _infra_observe(task_dir, out, tc)
                return "not-target", out
            _infra_update(task_dir, state="target-down", kind=tc[0], detail=tc[2], host_uptime_s=tc[1],
                          consecutive_failures=((_infra_read(task_dir) or {}).get("consecutive_failures") or 0) + 1)
    while True:
        d = _infra_read(task_dir) or {}
        if d.get("state") == "abort":  # another process aborted (its gate saw a foreign reboot): no more RECOVER
            return "abort", out
        pid = (d.get("last_recover") or {}).get("pid")
        # a recover child a killed call left behind: only when that call died mid-recovery
        if first and (prior_state == "recovering" or waited) and isinstance(pid, int) and _pid_alive(pid):
            _kill_pid_tree(pid)
        first = False
        reason = None
        if not cmd:
            reason = "no-recover-env"
        elif (d.get("recover_total") or 0) >= 2 * mx:
            reason = "recover-run-cap"
        elif (d.get("recover_attempts") or 0) >= mx:
            reason = "recover-exhausted"
        if reason:
            _infra_update(task_dir, state="abort", abort_reason=reason)
            return "abort", out
        n = (d.get("recover_attempts") or 0) + 1
        _infra_update(task_dir, state="recovering", recover_attempts=n,
                      recover_total=(d.get("recover_total") or 0) + 1)
        kind = d.get("kind")
        _infra_say(f"INFRA recovering kind={kind} attempt={n}/{mx} log={log or '-'}")
        rc, rout = _run_recover(task_dir, repo_root, cmd)
        parsed = _parse_ensure_line(rout)
        ok = rc == 0 and parsed is not None and parsed[0]
        rlog = _infra_write_log(task_dir, "recover", f"[validation_status] recover rc={rc}\n{rout}")
        last = dict((_infra_read(task_dir) or {}).get("last_recover") or {})
        last.update({"ts": _infra_now(), "rc": rc, "action": parsed[1] if ok else "fail", "log": rlog,
                     "pid": None})
        if (_infra_read(task_dir) or {}).get("state") == "abort":  # another process aborted during this RECOVER
            _infra_update(task_dir, last_recover=last)
            return "abort", out
        _infra_update(task_dir, last_recover=last, state="recovering")
        if parsed is not None and not parsed[0] and parsed[1] == "host-rebooted":
            # ensure saw a boot id other than the baseline while waiting for the box (D-DET point 3)
            ens_id = _parse_boot(rout)[0]
            tc2 = _target_check()
            new_id = (_parse_boot(tc2[3])[0] if tc2 else None) or ens_id
            _infra_host_rebooted(task_dir, new_id, tc2[3] if tc2 else "", tc2[1] if tc2 else None)
            return "abort", out
        if not ok:
            if _UUID_RE.match(os.environ.get("LAIATH_GPU_BOOT_ID", "")) and _abort_if_rebooted(task_dir, _target_check()):
                return "abort", out  # the box answered status after the failed ensure: a new boot id ends the loop
            continue
        _infra_say(f"INFRA recovered kind={kind} action={parsed[1]} attempt={n}/{mx}")
        if retry is None:
            return "recovered", ""
        ok2, out = retry()
        if ok2:
            _infra_clear(task_dir)
            return "recovered", out
        tc = _target_check()
        if _abort_if_rebooted(task_dir, tc):
            return "abort", out
        if tc is None or tc[0] == "ok":
            _infra_observe(task_dir, out, tc)  # target is up: a sync-failed state, not `recovering` (D3)
            return "not-target", out
        _infra_update(task_dir, state="target-down", kind=tc[0], detail=tc[2], host_uptime_s=tc[1],
                      consecutive_failures=((_infra_read(task_dir) or {}).get("consecutive_failures") or 0) + 1)


def _infra_gate(task_dir: Path, repo_root: Path, fail_out: str, retry=None, tc="check") -> tuple[str, str, str]:
    """A GPU infra failure point: status -> classify -> recover-or-abort.
    Returns (verdict, out, log): `recovered` (retry ok), `abort`, or `not-target` (today's outcome
    applies; `out` is the latest failing output)."""
    if tc == "check":
        tc = _target_check()
    rlog = _abort_if_rebooted(task_dir, tc)
    if rlog:
        return "abort", fail_out, rlog
    prior = (_infra_read(task_dir) or {}).get("state")
    log = _infra_observe(task_dir, fail_out, tc)
    if tc is None or tc[0] == "ok":
        return "not-target", fail_out, log
    verdict, out = _infra_recover(task_dir, repo_root, log, retry, prior_state=prior)
    d = _infra_read(task_dir) or {}
    return verdict, (out or fail_out), (d.get("log") or log)


def _wsl_launcher(path: str) -> bool:
    """A Windows `bash.exe` that starts the WSL VM (System32 / WindowsApps launcher), not a host POSIX shell."""
    p = path.replace("/", "\\").lower()
    return p.endswith("\\windows\\system32\\bash.exe") or "\\microsoft\\windowsapps\\" in p


def _posix_bash() -> str:
    """The bash that runs exec wrappers on this host. On Windows a PATH whose first `bash` is the WSL launcher
    (its commands, `ssh` included, would run inside the WSL VM) yields Git Bash instead (next to `git`, else under
    %ProgramFiles%\\Git); the launcher stays only when no Git Bash exists."""
    found = shutil.which("bash")
    if sys.platform != "win32" or not found or not _wsl_launcher(found):
        return found or "bash"
    cands = []
    git = shutil.which("git")
    if git:
        root = Path(git).resolve().parent.parent  # <Git>/cmd/git.exe or <Git>/bin/git.exe
        cands += [root / "bin" / "bash.exe", root / "usr" / "bin" / "bash.exe"]
    for env in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        if os.environ.get(env):
            cands.append(Path(os.environ[env]) / "Git" / "bin" / "bash.exe")
    for c in cands:
        if c.is_file() and not _wsl_launcher(str(c)):
            return str(c)
    return found


def _run_gpu_exec(exec_wrapper: str, arg: str, cwd: Path, *, input_bytes: bytes | None = None,
                  timeout: float | None = None, track: bool = True,
                  env: dict | None = None) -> tuple[int, str]:
    """Run `arg` through the GPU EXEC wrapper (or directly, if EXEC == "local").

    Keyword-only extensions (the live-capture second call, plan.md C4): `input_bytes` goes to the call's stdin
    (bytes I/O, output decoded with errors="replace"); `timeout` kills that call's tree on expiry and returns
    `(124, <partial output>)`; `track=False` never registers the call as the detached worker's in-flight child
    (`_CASE_PROC` / job-file `child` keep naming the case)."""
    bash = _posix_bash()
    shell_cmd = arg if exec_wrapper == "local" else f"{exec_wrapper} {shlex.quote(arg)}"
    tracked = track and _CHILD_NOTE is not None
    # Git Bash on Windows cuts a `-c` string past 8192 chars (the base64 probe command is ~12k): the quote never
    # closes, rc 2 `unexpected EOF`, and the wrapper never runs. A long command runs from a script file instead.
    script_file: str | None = None
    argv = [bash, "-c", shell_cmd]
    if sys.platform == "win32" and len(shell_cmd) > 8000:
        fd, script_file = laiath_tmp.mkstemp(prefix="vs-exec-", suffix=".sh")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(shell_cmd + "\n")
        argv = [bash, Path(script_file).as_posix()]
    try:
        return _run_gpu_exec_argv(argv, cwd, input_bytes, timeout, tracked, env)
    finally:
        if script_file:
            with contextlib.suppress(OSError):
                os.unlink(script_file)


def _run_gpu_exec_argv(argv: list[str], cwd: Path, input_bytes: bytes | None, timeout: float | None,
                       tracked: bool, env: dict | None = None) -> tuple[int, str]:
    if input_bytes is None and timeout is None and not tracked:
        proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                              env=env)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    binary = input_bytes is not None
    p = _popen_group(argv, phase="exec" if tracked else None, cwd=cwd, env=env, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, stdin=subprocess.PIPE if binary else subprocess.DEVNULL,
                     **({} if binary else {"text": True}))

    def _text(x: Any) -> str:
        return x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else (x or "")

    try:
        out, err = p.communicate(input=input_bytes, timeout=timeout)
        return p.returncode, _text(out) + _text(err)
    except subprocess.TimeoutExpired as exc:
        _kill_tree(p)
        out, err = exc.output, exc.stderr
        try:
            out, err = p.communicate(timeout=5)
        except (subprocess.SubprocessError, ValueError, OSError):
            pass
        return 124, _text(out) + _text(err)
    finally:
        if tracked:
            _popen_group_done("exec")


def _popen_group(argv: list[str], phase: str | None = None, **kw) -> subprocess.Popen:
    """Popen in its own process group / session so `_kill_tree` reaches the whole tree.

    Inside a detached worker (`_CHILD_NOTE` set) a spawn with a `phase` is recorded as the job file's `child`
    (RT-35) and as the in-flight process the worker's TERM/HUP handler ends; call `_popen_group_done(phase)` after it."""
    if sys.platform == "win32":
        kw["creationflags"] = kw.get("creationflags", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen(argv, **kw)
    if phase and _CHILD_NOTE is not None:
        _CASE_PROC["proc"] = p
        _note_child(p.pid, _proc_start(p.pid), phase)
    return p


def _popen_group_done(phase: str) -> None:
    if _CHILD_NOTE is not None:
        _CASE_PROC.pop("proc", None)
        _note_child(0, "", phase)


def _gpu_no_ship_env() -> None:
    """When LAIATH_GPU_SYNC is set, this process syncs before every tree-dependent exec: tell remote_test not to re-ship."""
    if os.environ.get("LAIATH_GPU_SYNC"):
        os.environ["LAIATH_GPU_NO_SHIP"] = "1"


def _sync_exec_override(sync_out: str, cmd: str) -> str | None:
    """The sync's EXEC text made to run the WHOLE case cmd: `cd '<dir>' && { <cmd>\\n}` (None when no EXEC line)."""
    seen = False
    text = None
    for line in sync_out.splitlines():
        line = line.strip()
        if line.startswith("SYNCED "):
            seen = True
        elif seen and line.startswith("EXEC "):
            text = line[len("EXEC "):].strip()
            break
    if text is None:
        return None
    if "\n" not in cmd:  # a one-line cmd: the EXEC line already holds it whole (detached-job key unchanged)
        return text
    first = next((ln.strip() for ln in cmd.splitlines() if ln.strip()), "")
    if first and text.endswith(first):
        prefix = text[:-len(first)]
    elif text.rstrip().endswith("&&"):
        prefix = text.rstrip() + " "
    else:
        return text
    return prefix + "{ " + cmd + "\n}"


def _run_shell(cmd: str, cwd: Path, extra_env: dict | None = None, timeout: float | None = None,
               phase: str | None = "sync", *, base_env: dict | None = None) -> tuple[int, str]:
    """Run a shell command directly — used for LAIATH_GPU_SYNC, not via EXEC.

    With `timeout` the tree is killed when it expires and rc is 124 (captured output kept).
    `phase` names the spawn in the detached job's `child` record."""
    env = dict(base_env) if base_env is not None else os.environ.copy()
    if extra_env:
        env.update(extra_env)
    env.pop("LAIATH_GPU_NO_SHIP", None)  # local shells (cases, RAs, drivers) ship as before
    bash = shutil.which("bash") or "bash"
    if timeout is None and _CHILD_NOTE is None:
        proc = subprocess.run([bash, "-c", cmd], cwd=cwd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    merged = timeout is not None
    p = _popen_group([bash, "-c", cmd], phase=phase, cwd=cwd, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT if merged else subprocess.PIPE,
                     text=True, env=env, stdin=subprocess.DEVNULL)
    try:
        out, err = p.communicate(timeout=timeout)
        return p.returncode, (out or "") + (err or "")
    except subprocess.TimeoutExpired:
        _kill_tree(p)
        try:
            out, _ = p.communicate(timeout=5)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            out = ""
        return 124, out or ""
    finally:
        if phase:
            _popen_group_done(phase)


def _save_sync_log(task_dir: Path, case_id: str, rc: int, out: str) -> str:
    """Write LAIATH_GPU_SYNC's full output to runs/<case>-<ts>-sync.log, print its last 20 lines to stderr, return the path."""
    runs_dir = task_dir / RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = runs_dir / f"{case_id}-{ts}-sync.log"
    log_path.write_text(f"[validation_status] LAIATH_GPU_SYNC rc={rc}\n{out}", encoding="utf-8")
    tail = "\n".join(out.splitlines()[-20:])
    print(f"validation_status: remote-stale (sync rc={rc}), sync output tail:\n{tail}", file=sys.stderr)
    return str(log_path)


def _rel_task_dir(task_dir: Path, repo_root: Path) -> str:
    try:
        return task_dir.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return ""


def _ship_task_rel(task_dir: Path, repo_root: Path) -> str:
    """`LAIATH_TASK_DIR` for a GPU sync / remote case: `_rel_task_dir`, else (the task dir of the main checkout
    driven from a linked worktree, whose repo-relative deps are hashed in the worktree) the worktree's own
    `.laiath/tasks/<name>` when it is a real dir inside `repo_root`; "" otherwise. Without it the sync shipped no
    task file and the case ran `bash .laiath/tasks/<task>/scenarios/...` against a missing file (exit 127)."""
    return _ship_task_check(task_dir, repo_root)[0]


def _ship_task_check(task_dir: Path, repo_root: Path) -> tuple[str, str]:
    """-> (rel, refusal). `refusal` is the line a caller prints and logs before it refuses to run the case ("" = ship
    `rel`). A mirror ships only when every driver file the case keys hash (`_driver_files`, all cases, task-dir
    relative) is byte-identical in the mirror; a no-mirror task dir outside the root is refused by name."""
    rel = _rel_task_dir(task_dir, repo_root)
    if rel:
        return rel, ""
    mirror = Path(repo_root) / _TASKS_PREFIX / Path(task_dir).name
    if mirror.is_dir() and mirror.resolve() == Path(task_dir).resolve():
        # a linked worktree's `.laiath/tasks` is a symlink to the main checkout's task store
        # (docs/architecture/task-isolation-worktree.md): the "mirror" is the task dir itself, so its
        # repo-relative path ships the same files and there is nothing to compare
        return f"{_TASKS_PREFIX}/{mirror.name}", ""
    if not (mirror.is_dir() and not mirror.is_symlink() and _rel_task_dir(mirror, repo_root)):
        line = f"TASK-DIR-NOT-SHIPPED {task_dir} outside {repo_root}, no mirror"
        _note_once(line)
        return "", line
    stale: list[str] = []
    try:
        cases = (_load_testset(task_dir) or {}).get("cases") or []
    except Exception:  # unreadable testset: nothing proves the mirror matches
        cases = []
        stale.append("validation-testset.yaml")
    for case in cases:
        try:
            files = _driver_files(case, task_dir)
        except Exception:
            continue
        for relp in files:
            if relp in stale:
                continue
            m = mirror / relp
            try:
                same = m.is_file() and m.read_bytes() == files[relp][0]
            except OSError:
                same = False
            if not same:
                stale.append(relp)
    if stale:
        line = "validation_status: REFUSED task-dir-mirror-stale " + " ".join(stale[:5])
        print(line, file=sys.stderr, flush=True)
        return "", line
    _note_once(f"TASK-DIR-MIRROR ship {_TASKS_PREFIX}/{mirror.name} of {repo_root} for {task_dir}")
    return f"{_TASKS_PREFIX}/{mirror.name}", ""


def _probe_cache_get(stamp: dict, machine: str, commit: str, exec_key: str = "") -> tuple[str, str, str | None] | None:
    """(device, host, bdf) of the cached probe, only for the same commit and box key (a second box or card never reuses it)."""
    entry = (stamp.get("probe") or {}).get(machine)
    if entry and entry.get("commit") == commit and entry.get("exec", "") == exec_key:
        return entry.get("device"), entry.get("host", ""), entry.get("bdf")
    return None


def _probe_cache_set(task_dir: Path, stamp: dict, machine: str, commit: str, exec_key: str,
                     device: str, host: str = "", bdf: str | None = None) -> None:
    stamp.setdefault("probe", {})[machine] = {"commit": commit, "exec": exec_key, "device": device, "host": host, "bdf": bdf}
    _stamp_path(task_dir).write_text(
        json.dumps(stamp, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _selector_export() -> str:
    sel = (os.environ.get(gpu_target.SELECTOR) or "").strip()
    if not sel:
        return ""
    return f"export ONEAPI_DEVICE_SELECTOR={shlex.quote(sel)} ZE_ENABLE_PCI_ID_DEVICE_ORDER=1; "


_BDF_PROBE = (
    'n={n}; i=0; for a in $(for r in /sys/class/drm/renderD*; do [ "$(cat "$r/device/vendor" 2>/dev/null)" = 0x8086 ] '
    '&& basename "$(readlink -f "$r/device")"; done 2>/dev/null | sort); do [ "$i" = "$n" ] && echo "$a"; '
    'i=$((i+1)); done; true'
)
_BDF_LIST = (
    'for r in /sys/class/drm/renderD*; do [ "$(cat "$r/device/vendor" 2>/dev/null)" = 0x8086 ] '
    '&& basename "$(readlink -f "$r/device")"; done 2>/dev/null | sort; true'
)
_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


_HOST_MARK = "LAIATH-BOX-HOST "
_BDF_MARK = "LAIATH-BOX-BDF-BEGIN"


def _parse_host_card(out: str, selector: str) -> "tuple[str, str | None]":
    """Host and bdf from marker-delimited probe output; wrapper banner lines (`REMOTE-TEST box=...`, `SYNCED`,
    `SHIP-DIR`, warnings) are ignored (HG-031: the first stdout line of a remote_test.py call is its banner)."""
    host, bdf, in_bdf = "", None, False
    listed: list[str] = []
    for raw in (out or "").splitlines():
        ln = raw.strip()
        if ln.startswith(_HOST_MARK):
            host = ln[len(_HOST_MARK):].strip()
        elif ln == _BDF_MARK:
            in_bdf = True
        elif in_bdf and selector and bdf is None and _BDF_RE.match(ln.lower()):
            bdf = ln.lower()
        elif in_bdf and not selector and _BDF_RE.match(ln.lower()):
            listed.append(ln.lower())
    if not selector and len(set(listed)) == 1:
        bdf = listed[0]
    return host, bdf


def _probe_host_card(exec_wrapper: str, repo_root: Path, selector: str) -> "tuple[str, str | None]":
    """(hostname, card bdf) through the exec wrapper; ("", None) on any failure (never blocks a run)."""
    cmd = "echo " + _HOST_MARK + "$(hostname)"
    if selector:
        idx = gpu_target.card_index(selector)
        bdf_cmd = os.environ.get("LAIATH_GPU_BDF_PROBE") or (_BDF_PROBE.format(n=idx) if idx is not None else "true")
        cmd = _selector_export() + cmd + "; echo " + _BDF_MARK + "; " + bdf_cmd
    else:
        cmd += "; echo " + _BDF_MARK + "; " + (os.environ.get("LAIATH_GPU_BDF_PROBE") or _BDF_LIST)
    try:
        rc, out = _run_gpu_exec(exec_wrapper, cmd, repo_root)
    except Exception:
        return "", None
    if rc != 0:
        return "", None
    return _parse_host_card(out, selector)


def _gpu_record_machine(machine) -> bool:
    """True for `gpu` and for the `LAIATH_GPU_MACHINE` label a `machine: gpu` case records under."""
    return machine == "gpu" or (bool(machine) and machine == (os.environ.get("LAIATH_GPU_MACHINE") or "").strip())


def _box_identity(machine: str, exec_wrapper: str | None, device: str | None, host: str, task_dir: Path,
                  bdf: str | None = None) -> dict:
    """Box that ran a record: {exec, host, gpu, name, card}. Policy matching keys on `exec` and, for a pinned entry, `card`."""
    # HG-006: a wrapper that pins its own card (`-- env ZE_AFFINITY_MASK=0`) records that pin as the card
    sel = gpu_target.device_pin(exec_wrapper, os.environ.get(gpu_target.SELECTOR))
    card = {"index": gpu_target.card_index(sel), "selector": sel, "bdf": bdf} if (sel and _gpu_record_machine(machine)) else None
    if _gpu_record_machine(machine):
        ex = gpu_target.exec_id(exec_wrapper)
        gpu = device
        host = host or ""
    else:
        ex = "local"
        gpu = None
        host = socket.gethostname()
    name = os.environ.get(gpu_target.BOX_ENV) or None
    if name is None:
        try:
            prim = gpu_target.boxes(task_dir).get(gpu_target.PRIMARY)
        except Exception:
            prim = None
        if prim and gpu_target.record_matches({"exec": ex, "card": card}, prim):
            name = gpu_target.PRIMARY
    out = {"exec": ex, "host": host, "gpu": gpu, "name": name, "card": card}
    if bdf and _gpu_record_machine(machine) and not sel:
        out["bdf"] = bdf  # unpinned single-GPU box: display only, `card` stays None
    return out


def _box_policy(case: dict, pid: object) -> "list[str] | str":
    b = case.get("boxes") if isinstance(case, dict) else None
    if b == "any":
        return "any"
    if isinstance(b, list) and b and all(isinstance(x, str) for x in b):
        return b
    return [gpu_target.PRIMARY] if perf_pid(pid) else "any"


def _box_allowed(record: dict, policy: "list[str] | str", task_dir: Path, known: dict | None = None) -> bool:
    if policy == "any":
        return True
    if known is None:
        known = gpu_target.boxes(task_dir)
    box = record.get("box")
    if not isinstance(box, dict):
        return gpu_target.PRIMARY in policy  # legacy record counts as the primary box
    if not known:
        return True  # no gpu-target record: one box, legacy behaviour
    for n in policy:
        ent = known.get(n)
        if ent and gpu_target.record_matches(box, ent):
            return True
    return False


def _finalize_run(
    args: argparse.Namespace,
    task_dir: Path,
    case: dict,
    stamp: dict,
    outcome: str,
    exit_code: int | None,
    duration_s: float,
    artifact: str,
    machine: str,
    device: str | None = None,
    remote_commit: str | None = None,
    inconclusive_reason: str | None = None,
    evidence: dict | None = None,
    perf: list | None = None,
    phases: dict | None = None,
    metric_failures: list | None = None,
    capture: list | None = None,
    stuck: dict | None = None,
    cleanup: dict | None = None,
    moment: dict | None = None,
    timeout_signal: dict | None = None,
    skip_reason: str | None = None,
    box: dict | None = None,
) -> int:
    """Append the run record, rebuild status.json, print the one summary line."""
    record: dict[str, Any] = {
        "case": args.case_id,
        "outcome": outcome,
        "writer": "run",
        "log_sha256": _file_sha256(Path(artifact)) if artifact else None,
        "artifact": artifact,
        "exit_code": exit_code,
        "duration_s": duration_s,
        "commit": stamp.get("commit", ""),
        "fingerprint": stamp.get("case_fingerprint") or stamp.get("fingerprint", ""),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tier": _case_tier(case),
        "def_hash": _case_def_hash(case),
        "drivers": _driver_hash(case, task_dir),
        "case_def": _canonical_case(case),
        "machine": machine,
        "device": device,
        "remote_commit": remote_commit if remote_commit is not None else stamp.get("commit", ""),
        "box": box if box is not None else _box_identity(
            machine, os.environ.get("LAIATH_GPU_EXEC") if _gpu_record_machine(machine) else None, device,
            getattr(args, "_box_host", "") or "", task_dir, getattr(args, "_box_bdf", None)),
    }
    if inconclusive_reason:
        record["inconclusive_reason"] = inconclusive_reason
    if skip_reason:
        record["skip_reason"] = skip_reason
    if evidence:
        record["evidence"] = evidence
    if perf is not None:
        record["perf"] = perf
    if phases is not None:
        record["phases"] = phases
    if metric_failures:
        record["metric_failures"] = metric_failures
    if capture:
        record["capture"] = capture
    if stuck:
        record["stuck"] = stuck
    if cleanup:
        record["cleanup"] = cleanup
    if moment:
        record["moment"] = moment
    if timeout_signal:
        record["timeout_signal"] = timeout_signal
    if getattr(args, "_cap", None):  # K1: the cap this run was bounded by and its basis
        record["cap"] = args._cap

    if getattr(args, "at_base_sha", None):
        record["at_base"] = True
        record["commit"] = args.at_base_sha
        if getattr(args, "at_base_experiment", None):
            record["experiment"] = args.at_base_experiment
    if getattr(args, "forced_probe", None):
        record.update(args.forced_probe)
    if getattr(args, "shared_output", None):
        record["shared_output"] = args.shared_output

    if stamp.get("tree"):
        record["tree"] = stamp["tree"]
    if getattr(args, "at_base_sha", None):
        reasons: list[str] = []
    elif "pending_reason" in stamp:
        reasons = list(stamp["pending_reason"])
    else:
        reasons = _pending_reasons(get_repo_root(), task_dir, case, _load_testset(task_dir), "", _read_runs(task_dir))
        if stamp.get("scope_dirty"):
            reasons.insert(0, "code")
    pending = bool(reasons)
    if pending and not stamp.get("tree"):
        print("validation_status: could not snapshot the working tree", file=sys.stderr)
        return 1
    if pending:
        record["pending_reason"] = reasons
    if stamp.get("sync_commit"):  # a committed run on a tree dirty outside its scope also syncs a snapshot
        record["sync_commit"] = stamp["sync_commit"]

    runs_path = task_dir / (PENDING_FILE if pending else RUNS_FILE)
    claim_round = getattr(args, "_claim_round", None)

    def _feed(state: dict) -> None:
        """Claim finish, inside the same critical section as the record writes (Design 9).
        A secondary never releases here: a box fault leaves the claim running, else it
        finishes only a claim it still owns."""
        if claim_round:
            _cbox = getattr(args, "_claim_box", None)
            secondary = bool(_cbox) and sweep_state.role(_cbox) != sweep_state.PRIMARY
            if secondary and _box_fault(outcome, inconclusive_reason):
                return
            for rnd in state["rounds"]:
                if rnd.get("id") == claim_round and any(c["id"] == args.case_id for c in rnd["cases"]):
                    sweep_state.finish_claim(rnd, args.case_id, outcome, artifact or None,
                                             owner=(_cbox, os.getpid()) if secondary else None)

    try:
        with _sweep_lock(task_dir) as held:  # ONE acquire: records, status files and the claim (RT-5/RT-7)
            if held is None:
                raise sweep_state.LockTimeout(str(task_dir / sweep_state.LOCK_FILE))
            with runs_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            _snapshot_drivers(case, task_dir, record.get("drivers"))
            _anchor_baselines(task_dir, [record])
            if pending:
                repo_root = get_repo_root()
                status = _write_verify_status(
                    task_dir, repo_root, _load_testset(task_dir), stamp["tree"]
                )
                _load_current_status(task_dir)  # the committed file too: key_edits / gate_ready (RT-01)
            else:
                status = _load_current_status(task_dir)
            sweep_state.update(task_dir, _feed)  # never `mutate`: the lock is held and not reentrant
    except sweep_state.LockTimeout as e:
        print(f"LOCK-TIMEOUT {e}", flush=True)
        return 6

    open_ids = []
    for slugs in status["taxonomy"].values():
        for entries in slugs.values():
            for entry in entries:
                if entry["state"] != "fresh":
                    open_ids.append(f"{entry['id']}:{entry['state']}")
                elif entry.get("last_outcome") != "PASS":
                    open_ids.append(f"{entry['id']}:{entry.get('last_outcome')}")

    gate_ready = status["summary"]["gate_ready"]
    print(
        f"{args.case_id} {outcome} exit={exit_code} {duration_s:.0f}s log={artifact} "
        f"gate_ready={str(gate_ready).lower()} open={open_ids}"
        + (" (uncommitted: pending)" if pending else "")
        + (f" reason={','.join(reasons)}" if pending else "")
        + (f" inconclusive_reason={inconclusive_reason}" if inconclusive_reason else "")
        + (f" box={gpu_target.box_label(record['box'])}" if record.get("box") else "")
    )
    args.last_result = {
        "outcome": outcome, "exit_code": exit_code, "duration_s": duration_s,
        "artifact": artifact, "gate_ready": gate_ready, "pending": pending,
        "inconclusive_reason": inconclusive_reason,
    }
    return 0


def _load_current_status(task_dir: Path) -> dict:
    """Build+write validation-status.json (via `cmd_build`, output silenced)
    then read it back. Shared by `_finalize_run`, `_smoke_red`, and the
    blocked-by gate in `cmd_run` so they all see the same fresh status."""
    with contextlib.redirect_stdout(io.StringIO()):
        cmd_build(argparse.Namespace(task_dir=str(task_dir)))
    return json.loads((task_dir / STATUS_FILE).read_text(encoding="utf-8"))


def _verify_status(task_dir: Path, repo_root: Path, testset: object, tree: str) -> dict:
    """Working-tree view: runs file + pending records judged against `tree`."""
    status = _compute_status(
        task_dir, repo_root, testset, ref=tree, extra_runs=_read_runs(task_dir, PENDING_FILE)
    )
    status["view"] = "working-tree"
    return status


def _write_verify_status(task_dir: Path, repo_root: Path, testset: object, tree: str) -> dict:
    """Build + write validation-status.verify.json (the scratch copy); never touches the committed status."""
    status = _verify_status(task_dir, repo_root, testset, tree)
    (task_dir / VERIFY_STATUS_FILE).write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return status


# Any brief basename under <task>/wp/ (WP*.md, and kernel briefs such as KR1.md owned by kernel-design-impl; HG-016).
_WP_BRIEF_RE = re.compile(r"^[\w.+-]+\.md$")


_WP_LEDGER_MISSING_SEEN: set[str] = set()


def _wp_pending(task_dir: Path, cases: list) -> dict[str, list[str]]:
    """plan.md §K12, §6.3 C-LEDGER: `{case id: ["<w>:<state>", ...]}` for every case whose `wp:` names a WP with no
    completed implement item (`pending`, `in_progress` or `unregistered`). The ledger is `$LAIATH_SUBTASKS_FILE` when
    set (it wins over the task file; set but missing = empty ledger + stderr `WP-LEDGER-MISSING <path>`, no fallback),
    else `<task>/subtasks.json`. Only items whose brief is under this task's `wp/` count. `{}` (rule off) when the
    ledger is missing/unreadable or has no such item."""
    import subtasks  # sibling module in .laiath/scripts
    task_dir = Path(task_dir)
    env_ledger = os.environ.get("LAIATH_SUBTASKS_FILE")
    ledger_path = Path(env_ledger) if env_ledger else task_dir / "subtasks.json"
    if env_ledger and not ledger_path.is_file():
        if str(ledger_path) not in _WP_LEDGER_MISSING_SEEN:
            _WP_LEDGER_MISSING_SEEN.add(str(ledger_path))
            print(f"WP-LEDGER-MISSING {ledger_path}", file=sys.stderr)
        return {}
    try:
        items = (subtasks.load_ledger(ledger_path).get("items") or {})
    except (OSError, ValueError, AttributeError):
        return {}
    brief_re = re.compile(r"(?:^|/)" + re.escape(task_dir.resolve().name if not task_dir.name else task_dir.name)
                          + r"/wp/([\w.+-]+\.md)$")
    by_wp: dict[str, set[str]] = {}
    for it in (items.values() if isinstance(items, dict) else items):
        if not isinstance(it, dict):
            continue
        m = brief_re.search(str(it.get("brief") or "").replace("\\", "/"))
        if m and _WP_BRIEF_RE.match(m.group(1)):
            by_wp.setdefault(m.group(1)[:-3], set()).add(str(it.get("status") or ""))
    if not by_wp:
        return {}
    out: dict[str, list[str]] = {}
    for c in cases:
        if not isinstance(c, dict) or not c.get("id"):
            continue
        wps = c.get("wp") or []
        open_wps = []
        for w in (wps if isinstance(wps, list) else [wps]):
            st = by_wp.get(str(w))
            state = (
                "unregistered" if not st else "completed" if "completed" in st
                else "pending" if "pending" in st else "in_progress" if "in_progress" in st else "cancelled"
            )
            if state in ("pending", "in_progress", "unregistered"):
                open_wps.append(f"{w}:{state}")
        if open_wps:
            out[c["id"]] = open_wps
    return out


def _smoke_red(status: dict, skip=()) -> list[str]:
    """`<id>:<state|outcome>` for every tier0 case without a fresh PASS in `status` (a view); ids in `skip`
    (WP-pending cases, plan.md §K12) are not listed."""
    red = []
    for slugs in status["taxonomy"].values():
        for entries in slugs.values():
            for e in entries:
                if not is_tier0(e) or e["id"] in skip:
                    continue
                if e["state"] != "fresh":
                    red.append(f"{e['id']}:{e['state']}")
                elif e.get("last_outcome") != "PASS":
                    red.append(f"{e['id']}:{e.get('last_outcome')}")
    return red


_SHARE_UNSAFE_RE = re.compile(
    r"(?<![\w./-])(?:cd|pushd|popd|export|source|eval|exec)(?![\w./-])|set -a|\$\(|`"
    r"|(?:^|[;&|])\s*[A-Za-z_]\w*="
)
_SHARE_PRODUCER_RE = re.compile(
    r"(?:(?<=^)|(?<=; )|(?<=&& ))(python3 ([A-Za-z0-9_./-]+\.py)) 2>&1 \| "
    r"(?=((?:grep -E '[^']*'|tail -\d+))(?:$| && |; ))"
)

_HH_EXPORT_RE = re.compile(r"""export\s(?:[^;'"]|'[^']*'|"[^"]*")*;\s*""")
_HH_RE = re.compile(r"host-helper\s+([A-Za-z0-9._-]+)\s+(.*)\Z", re.S)
_HH_ARGS_RE = re.compile(r"[A-Za-z0-9._=:/@+, -]*\Z")


def _host_helper_local(cmd: str) -> str:
    """Shell form of a leading `host-helper <name> <args> -- <cmd>` (after `export ...; ` statements) for a run
    on this machine, same contract as the CI exec wrapper: the exports go into the inner cmd; a helper that is
    not installed -> `ENV-MISSING host-helper <name>: not installed` on stderr and exit 75; no ` -- ` or args
    that are not plain words -> exit 2. Any other cmd is returned unchanged."""
    pos = 0
    while (m := _HH_EXPORT_RE.match(cmd, pos)):
        pos = m.end()
    m = _HH_RE.match(cmd, pos)
    if not m:
        return cmd
    name, after = m.group(1), m.group(2)
    if after.startswith("-- "):
        args, inner = "", after[3:]
    elif " -- " in after:
        args, inner = after.split(" -- ", 1)
    else:
        return "echo \"validation_status: host-helper needs '-- <cmd>'\" >&2; exit 2"
    if not _HH_ARGS_RE.match(args):
        return "echo 'validation_status: host-helper args must be plain words' >&2; exit 2"
    return (f'h="$HOME/.harness-host-helpers/current/{name}"; if [ ! -x "$h" ]; then '
            f"echo 'ENV-MISSING host-helper {name}: not installed' >&2; exit 75; fi; "
            f'exec "$h" run {args + " " if args else ""}-- bash -c {shlex.quote(cmd[:pos] + inner)}')


# The case in flight (worker only reads it from its TERM/HUP handler) and the worker's job-file `child` writer.
_CASE_PROC: dict[str, Any] = {}
_CHILD_NOTE: Any = None  # callable(pid, start, phase) set by the detached worker; pid 0 clears `child`


def _note_child(pid: int, start: str, phase: str) -> None:
    if _CHILD_NOTE is not None:
        try:
            _CHILD_NOTE(pid, start, phase)
        except Exception:  # noqa: BLE001 - bookkeeping must never fail a case
            pass


def _proc_start(pid: int) -> str:
    """Process start-time token (pid-reuse guard): Linux /proc/<pid>/stat field 22, Windows creation FILETIME; '' if unreadable."""
    if sys.platform.startswith("linux"):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
        except (OSError, IndexError):
            return ""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            vp = ctypes.c_void_p
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = vp
            k32.GetProcessTimes.argtypes = [vp] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            k32.GetProcessTimes.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [vp]
            h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return ""
            try:
                created, ended, kern, user = (wintypes.FILETIME() for _ in range(4))
                if not k32.GetProcessTimes(h, ctypes.byref(created), ctypes.byref(ended),
                                           ctypes.byref(kern), ctypes.byref(user)):
                    return ""
                return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
            finally:
                k32.CloseHandle(h)
        except (OSError, AttributeError, ImportError):
            return ""
    return ""


def _win_job_kill_on_close(k32: Any, job: Any, on: bool) -> bool:
    import ctypes
    from ctypes import wintypes

    class _Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _Io(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _Ext(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _Basic), ("IoInfo", _Io), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    info = _Ext()
    info.BasicLimitInformation.LimitFlags = 0x2000 if on else 0  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    return bool(k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)))  # 9 = ExtendedLimitInformation


def _win_job_create() -> tuple[Any, Any, Any] | None:
    """Windows (plan C3): a Job object with KILL_ON_JOB_CLOSE -> (kernel32, ntdll, job handle), or None if unavailable."""
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        ntdll = ctypes.WinDLL("ntdll")
        vp = ctypes.c_void_p
        k32.CreateJobObjectW.argtypes = [vp, ctypes.c_wchar_p]
        k32.CreateJobObjectW.restype = vp
        k32.SetInformationJobObject.argtypes = [vp, ctypes.c_int, vp, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [vp, vp]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [vp]
        k32.CloseHandle.restype = wintypes.BOOL
        ntdll.NtResumeProcess.argtypes = [vp]
        ntdll.NtResumeProcess.restype = ctypes.c_long
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        if not _win_job_kill_on_close(k32, job, True):
            k32.CloseHandle(job)
            return None
        return k32, ntdll, job
    except (OSError, AttributeError, ImportError):
        return None


def _win_job_adopt(handles: tuple[Any, Any, Any], proc: subprocess.Popen) -> None:
    """Put the CREATE_SUSPENDED `proc` into the job, then resume it: no descendant can start outside the job."""
    k32, ntdll, job = handles
    try:
        k32.AssignProcessToJobObject(job, int(proc._handle))  # type: ignore[attr-defined]
    finally:
        ntdll.NtResumeProcess(int(proc._handle))  # type: ignore[attr-defined]


def _kill_case_group() -> None:
    """Worker TERM/HUP path: end the case in flight. POSIX: TERM to its group (the leader gives 5 s grace), then KILL."""
    proc = _CASE_PROC.get("proc")
    if proc is None:
        return
    if sys.platform == "win32":
        _kill_tree(proc)
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        try:  # not proc.poll(): the interrupted wait() holds Popen's waitpid lock, so poll() would stay None
            if os.waitpid(proc.pid, os.WNOHANG)[0] != 0:
                break
        except ChildProcessError:
            break
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


def _leader_main(raw: list[str]) -> int:
    """Hidden `_leader <parent pid> -- <argv>` (Linux): the case's process-group leader.

    `_kill_tree` / `_popen_group` were considered and rejected for this job: neither survives SIGKILL of
    its parent, and a SIGKILLed worker would leave the case (and its ssh client, hence the remote GPU
    process) running. PR_SET_PDEATHSIG makes the kernel TERM this leader when the worker dies, and the
    leader then ends the whole group. The child runs in the leader's own group (the leader is the
    session/group leader), so `killpg(leader pid)` from anywhere (timeout path, JOB-LOST) reaches every member.
    """
    if len(raw) < 3 or raw[1] != "--":
        print("usage: _leader <parent pid> -- <argv>", file=sys.stderr)
        return 2
    ppid = int(raw[0])
    argv = raw[2:]
    pgid = os.getpgrp()
    state: dict[str, Any] = {"term_at": None}

    def _group_term() -> None:
        try:
            os.killpg(pgid, signal.SIGTERM)  # includes this process: the handler is a no-op the second time
        except OSError:
            pass

    def _on_term(signum: int, frame: Any) -> None:
        if state["term_at"] is None:
            state["term_at"] = time.monotonic()
            _group_term()

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGHUP, _on_term)
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        have_pdeathsig = libc.prctl(1, int(signal.SIGTERM), 0, 0, 0) == 0  # PR_SET_PDEATHSIG = 1
    except (ImportError, OSError, AttributeError):
        have_pdeathsig = False
    if not have_pdeathsig:
        print("LEADER-NOPDEATHSIG", flush=True)  # the next `wait` kills the recorded group instead (RT-46)
    if os.getppid() != ppid:  # the worker died before the prctl took effect
        return 143
    child = subprocess.Popen(argv)
    if state["term_at"] is not None:
        _group_term()

    def _others_alive() -> bool:
        me = os.getpid()
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit() and int(entry.name) != me:
                try:
                    fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                except (OSError, IndexError):
                    continue
                if fields[0] != "Z" and fields[2] == str(pgid):
                    return True
        return False

    rc: int | None = None
    while rc is None:
        try:
            rc = child.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            t = state["term_at"]
            if t is not None and time.monotonic() - t >= 5.0:
                os.killpg(pgid, signal.SIGKILL)  # ends this process too
    t = state["term_at"]
    if t is not None:
        while _others_alive() and time.monotonic() - t < 5.0:
            time.sleep(0.1)
        if _others_alive():
            os.killpg(pgid, signal.SIGKILL)
    return 128 - rc if rc < 0 else rc


# Task builds carry line tables (plan D20-D24); nightly/release builds and laiath/Cargo.toml are untouched.
CASE_BUILD_ENV = {"CARGO_PROFILE_RELEASE_DEBUG": "line-tables-only"}
_BUILD_PROFILE_STAMP = ".laiath-build-profile"
_WIN_BASH_ARG_MAX = 7000  # below Git Bash's ~8K argv truncation (measured: 8000 chars intact, 8300 cut)

# --- live-process evidence capture (skills/debug/live_capture, plan.md C4) ---------------------
_DEVLOST_RE = re.compile(
    r"UR_RESULT_ERROR_DEVICE_LOST|ZE_RESULT_ERROR_DEVICE_LOST|DEVICE_LOST|[Dd]evice lost")
# Death reports only (RT-04): a plain `panicked at` / a bare `Aborted:` driver line is an ordinary FAIL.
_SIGNAL_RE = re.compile(
    r"\b\d+\s+(?:Segmentation fault|Aborted|Bus error|Illegal instruction|Floating point exception)\b"
    r"|core dumped|terminate called after throwing|Fatal Python error|\bSIG(?:SEGV|ABRT|BUS|ILL|FPE)\b"
    r"|STATUS_(?:ACCESS_VIOLATION|STACK_BUFFER_OVERRUN|HEAP_CORRUPTION)"
    r"|(?i:0xc0000005|0xc0000409|0xc0000374)"
    r"|(?<!\d)-(?:1073741819|1073740791|1073740940)(?!\d)"
    r"|\brc=-(?:4|6|7|8|11)\b")
_SIGNAL_EXIT_CODES = (132, 133, 134, 135, 136, 139)
_SERVER_LOG_RE = re.compile(r"^SERVER_LOG[ \t]+([^\r\n]+)", re.M)
_LIVE_CAPTURE_RE = re.compile(r"^LIVE-CAPTURE[ \t]+([^\r\n]*)", re.M)
_CAPTURE_STATUSES = ("ok", "partial", "failed", "refused", "none")


def _capture_budget() -> int:
    try:
        return max(1, int(os.environ.get("LAIATH_CAPTURE_BUDGET", "90")))
    except ValueError:
        return 90


def _remote_autoinstall_export() -> str:
    """The export-only statement that carries the dbg-tools auto-install switch to a remote exec target (plan K6,
    revised by D23): install is on by default, so a fresh remote host provisions itself. Only a local value in
    autoinstall's own falsy set (`autoinstall._enabled`: any value but unset, empty, 1, on, yes, true) exports `=0`;
    otherwise the remote env's own value wins and unset there means on."""
    skill = str(Path(__file__).resolve().parents[2] / "skills" / "debug" / "live_capture")
    added = skill not in sys.path
    if added:  # scoped: a lasting entry would let `_Liveness` import this tree's judge, not `cap.repo_root`'s
        sys.path.insert(0, skill)
    try:
        import autoinstall  # one falsy set (DA-17): never a second list here
    finally:
        if added and skill in sys.path:
            sys.path.remove(skill)
    if not autoinstall._enabled(os.environ):
        return "export LAIATH_DBG_AUTOINSTALL=0; "
    return 'export LAIATH_DBG_AUTOINSTALL="${LAIATH_DBG_AUTOINSTALL-1}"; '


def _server_log_paths(text: str, cwd: Path) -> list[Path]:
    """Files the case log declares with `SERVER_LOG <path>` (relative paths resolve against the case cwd)."""
    out: list[Path] = []
    for m in _SERVER_LOG_RE.finditer(text):
        p = Path(m.group(1).strip())
        p = p if p.is_absolute() else cwd / p
        if p not in out:
            out.append(p)
    return out


def _capture_call(prefix: list[str], tail: list[str], budget: int, cwd: Path) -> dict:
    """One capture subprocess -> {status, reason, summary}. Bounded at budget + 10 s; on expiry only the CAPTURE
    process tree is killed, never the case. It is not registered as the worker's in-flight child (RT-02)."""
    kw: dict[str, Any] = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    try:
        p = subprocess.Popen(
            [*prefix, *tail], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, **kw)
    except OSError:
        return {"status": "failed", "reason": "spawn-error", "summary": ""}
    try:
        out_b, _ = p.communicate(timeout=budget + 10)
    except subprocess.TimeoutExpired:
        _kill_tree(p)
        try:
            p.communicate(timeout=5)
        except (subprocess.SubprocessError, OSError):
            pass
        return {"status": "failed", "reason": "capture-timeout", "summary": ""}
    return _parse_capture_out(out_b.decode("utf-8", errors="replace"))


def _parse_capture_out(text: str) -> dict:
    """The last `LIVE-CAPTURE` line of a capture call's output -> {status, reason, summary}."""
    lines = _LIVE_CAPTURE_RE.findall(text)
    if not lines:
        return {"status": "failed", "reason": "no-output", "summary": ""}
    last = lines[-1]
    m_st = re.search(r"\bstatus=(\S+)", last)
    m_su = re.search(r"\bsummary=(.+?)(?:\s+reason=|\s*$)", last)
    m_re = re.search(r"\breason=(\S+)", last)
    status = m_st.group(1) if m_st and m_st.group(1) in _CAPTURE_STATUSES else "failed"
    summary = m_su.group(1).strip() if m_su else ""
    return {"status": status, "reason": m_re.group(1) if m_re else "", "summary": "" if summary == "-" else summary}


class _Capture:
    """Evidence capture of one local `cmd_run`: hang (timeout), devlost (watcher) and crash (post-run) records.

    A capture never changes the outcome and never raises out of a callback; every call is bounded by
    `LAIATH_CAPTURE_BUDGET` + 10 s. `records` hold the CAPTURE line values (`_finalize_run(capture=...)`)."""

    def __init__(self, repo_root: Path, cap_dir: Path, start_epoch: int, case_cmd: str) -> None:
        self.repo_root = repo_root
        self.cap_dir = cap_dir
        self.start_epoch = start_epoch
        self.case_cmd = case_cmd
        self.budget = _capture_budget()
        self.prefix = self._prefix()
        self.records: list[dict] = []
        self.lock = threading.Lock()
        self.devlost: dict | None = None
        self.gpu_none_first = False
        self.pid: int | None = None  # the case process (first on_timeout / on_devlost call): the `gpu --tree` target
        self.timeout_started = False  # set by on_timeout under the lock: a hang capture is (or was) running
        self.timeout_done = False  # set by on_timeout under the lock when it returns: the kill is decided

    def _prefix(self) -> list[str] | None:
        seam = os.environ.get("LAIATH_CAPTURE_CMD")  # test seam: replaces [python, proc_snapshot.py]
        if seam:
            try:
                return shlex.split(seam) or None
            except ValueError:
                return None
        script = self.repo_root / "skills" / "debug" / "live_capture" / "proc_snapshot.py"
        return [sys.executable, str(script)] if script.is_file() else None

    def _rel(self, p: str | Path) -> str:
        q = Path(p)
        q = q if q.is_absolute() else self.repo_root / q
        try:
            return q.resolve().relative_to(self.repo_root.resolve()).as_posix()
        except (ValueError, OSError):
            return q.as_posix()

    def _call(self, tail: list[str]) -> dict:
        if self.prefix is None:
            return {"status": "refused", "reason": "no-script", "summary": ""}
        try:
            self.cap_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return {"status": "failed", "reason": "capture-error", "summary": ""}
        return _capture_call(self.prefix, tail, self.budget, self.repo_root)

    def _hang(self, pid: int) -> dict:
        return self._call(["hang", "--tree", str(pid), "--out", str(self.cap_dir), "--budget", str(self.budget)])

    def _gpu(self) -> dict:
        tree = ["--tree", str(self.pid)] if self.pid is not None else []
        return self._call(["gpu", "--since", str(self.start_epoch), *tree, "--out", str(self.cap_dir)])

    def _record(self, kind: str, res: dict, **extra: Any) -> dict:
        rec = {
            "kind": kind, "status": res["status"], "dir": self._rel(self.cap_dir),
            "summary": self._rel(res["summary"]) if res.get("summary") else "-",
            "reason": res.get("reason") or "-", **extra,
        }
        self.records.append(rec)
        return rec

    def on_timeout(self, proc: subprocess.Popen) -> None:
        """Called by `_exec_logged` BEFORE the tree is killed. A devlost capture already holds the stacks."""
        self.pid = proc.pid
        try:
            with self.lock:
                self.timeout_started = True
                try:
                    if self.devlost is None:
                        self._record("hang", self._hang(proc.pid))
                finally:
                    self.timeout_done = True
        except Exception:
            self._record("hang", {"status": "failed", "reason": "capture-error"})

    def on_devlost(self, proc: subprocess.Popen) -> None:
        """Watcher thread, first device-lost line: stacks while the process is alive + GPU evidence.

        At most one `hang` capture per run (RT-09): a line that arrives while `on_timeout` is capturing adds only the
        GPU evidence once the timeout capture returns; a line that arrives after the kill is decided is ignored."""
        if self.pid is None:
            self.pid = proc.pid
        seen_during_timeout = self.timeout_started
        if self.timeout_done:
            return
        try:
            with self.lock:
                if self.devlost is not None:
                    return
                if seen_during_timeout or any(r["kind"] == "hang" for r in self.records):
                    gpu = self._gpu()
                    self.devlost = self._record(
                        "devlost", {"status": gpu["status"], "reason": "hang-captured", "summary": gpu.get("summary", "")},
                        gpu=gpu["status"])
                    self.gpu_none_first = gpu["status"] == "none"
                    return
                if proc.poll() is None:
                    hang = self._hang(proc.pid)
                else:
                    hang = {"status": "refused", "reason": "process-exited", "summary": ""}
                gpu = self._gpu()
                self.devlost = self._record("devlost", hang, gpu=gpu["status"])
                self.gpu_none_first = gpu["status"] == "none"
        except Exception:
            self.devlost = self._record("devlost", {"status": "failed", "reason": "capture-error"})

    def finish(self, output: str, exit_code: int | None, timed_out: bool, cwd: Path) -> None:
        """After the case ended: the late `gpu --since` pass (RT-S5), then the signal-death collection (D27)."""
        try:
            if self.devlost is not None and self.gpu_none_first:
                late = self._gpu()
                self.devlost["gpu"] = late["status"]
                if late["status"] == "ok" and late.get("summary"):
                    self.devlost["summary"] = self._rel(late["summary"])
            if exit_code != 0 or timed_out:
                self._crash(output, exit_code, cwd)
        except Exception:
            pass

    def _side_logs(self, output: str, cwd: Path) -> list[tuple[str, str]]:
        """The declared `SERVER_LOG <path>` files of a local case (last 1 MiB each)."""
        out: list[tuple[str, str]] = []
        for p in _server_log_paths(output, cwd):
            try:
                with p.open("rb") as f:
                    f.seek(0, os.SEEK_END)
                    size = f.tell()
                    f.seek(max(0, size - (1 << 20)))
                    out.append((self._rel(p), f.read().decode("utf-8", errors="replace").replace("\r\n", "\n")))
            except OSError:
                continue
        return out

    def _crash(self, output: str, exit_code: int | None, cwd: Path) -> None:
        sources: list[tuple[str, str]] = [("case log", output)] + self._side_logs(output, cwd)
        parts: list[str] = []
        for name, text in sources:
            m = _SIGNAL_RE.search(text)
            if m:
                start = text.rfind("\n", 0, m.start()) + 1
                parts.append(f"=== {name} (from the first death line) ===\n{text[start:]}")
        if not parts and exit_code in _SIGNAL_EXIT_CODES:
            parts.append(f"=== case exit code ===\n{exit_code}\n")
        if not parts:
            return
        gpu = self._gpu()
        excerpt = self.cap_dir / "crash-excerpt.txt"
        script = self._rel(Path("skills") / "debug" / "live_capture" / "proc_snapshot.py")
        try:
            self.cap_dir.mkdir(parents=True, exist_ok=True)
            excerpt.write_text("\n".join(parts), encoding="utf-8")
            (self.cap_dir / "rerun.txt").write_text(
                "# One crash run under the capture (plan D11); replace <cmd> by the crashing server command.\n"
                f"python {script} crash --out {self._rel(self.cap_dir)}/crash-run -- {self.case_cmd}\n",
                encoding="utf-8")
            res = {"status": "ok", "reason": "", "summary": str(excerpt)}
        except OSError:
            res = {"status": "failed", "reason": "write-error", "summary": ""}
        self._record("crash", res, gpu=gpu["status"])

    def emit(self, log_path: Path) -> None:
        """One CAPTURE line per record, appended to the case log and printed (before the TIMEOUT note)."""
        if not self.records:
            return
        lines = [
            f"[validation_status] CAPTURE kind={r['kind']} status={r['status']} dir={r['dir']} "
            f"summary={r['summary']} reason={r['reason']}" for r in self.records
        ]
        with log_path.open("a", encoding="utf-8") as log_f:
            log_f.write("\n" + "\n".join(lines) + "\n")
        for ln in lines:
            print(ln, flush=True)


class _RemoteCapture(_Capture):
    """Evidence capture of one case run through a remote exec wrapper (plan.md C4, A5, RT-02, RT-03).

    Each capture is a second, unregistered, bounded `_run_gpu_exec` call: the skill scripts travel as a base64
    tar.gz on stdin, the script finds the case process by `LAIATH_CASE_TAG` and returns one bundle that
    `stacks.split_bundle` (the skill's own reader) writes into the capture dir. The case group stays the
    worker's in-flight child (`track=False`), a hung wrapper is cut at budget + 10 s."""

    def __init__(self, repo_root: Path, cap_dir: Path, start_epoch: int, case_cmd: str,
                 exec_wrapper: str, tag: str, case_log: Path) -> None:
        super().__init__(repo_root, cap_dir, start_epoch, case_cmd)
        self.exec_wrapper = exec_wrapper
        self.tag = tag
        self.case_log = case_log
        self._payload: bytes | None | bool = False  # False = not built yet

    def _prefix(self) -> list[str] | None:
        return []  # no local prefix: the script runs on the remote side

    @staticmethod
    def _probe_env() -> dict:
        """The env of a probe call: LAIATH_GPU_NO_SHIP=1, since the probe brings its own scripts on stdin and needs no
        tree. Without it every call ships the working tree first: the machine writer's sample waited on the box ship
        lock past its 30 s cap (box shown unreachable, `sample-unavailable`) and each ship removed the box's
        `.synced_commit` (HG-007 exp-5/6, same class)."""
        return {**os.environ, "LAIATH_GPU_NO_SHIP": "1"}

    def _payload_b64(self) -> bytes | None:
        """base64 of a tar.gz of skills/debug/live_capture/*.py of THIS harness tree (top-level only, no tests)."""
        if self._payload is False:
            src = self.repo_root / "skills" / "debug" / "live_capture"
            files = sorted(p for p in src.glob("*.py") if p.is_file()) if src.is_dir() else []
            if not any(p.name == "proc_snapshot.py" for p in files):
                self._payload = None
            else:
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                    for p in files:
                        tf.add(p, arcname=p.name)
                self._payload = base64.b64encode(buf.getvalue())
        return self._payload or None

    @staticmethod
    def _declared_logs(text: str) -> list[str]:
        out: list[str] = []
        for m in _SERVER_LOG_RE.finditer(text):
            p = m.group(1).strip()
            if p and p not in out:
                out.append(p)
        return out

    def _case_log_text(self) -> str:
        try:
            return self.case_log.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            return ""

    @staticmethod
    def _wrap(py_args: str) -> str:
        """The remote one-liner: unpack the skill scripts into a temp dir that the EXIT trap removes (no leftovers),
        then run `proc_snapshot.py <py_args>` (plan K7)."""
        return ("export LAIATH_CAPTURE=1; " + _remote_autoinstall_export() +
                "d=$(mktemp -d) && trap 'rm -rf \"$d\"' EXIT && "
                'base64 -d | tar -xz -C "$d" && '
                f'{PY_PORTABLE} "$d/proc_snapshot.py" {py_args}')

    def _exec_py(self, sub_args: str, timeout: float) -> tuple[int, str]:
        """One bounded, untracked exec call of a read-only probe (`sample` / `reap` / `machine`): (rc, output).
        No payload -> (127, ''); a hung wrapper is cut at `timeout` -> (124, partial output)."""
        payload = self._payload_b64()
        if payload is None:
            return 127, ""
        try:
            return _run_gpu_exec(self.exec_wrapper, self._wrap(sub_args), self.repo_root, input_bytes=payload,
                                 timeout=timeout, track=False, env=self._probe_env())
        except OSError:
            return 127, ""

    _MACHINE_FORMS = ("posix", "python", "python3")
    _form: str | None = None  # the machine-sample form that last worked on this target (per instance)

    def machine_sample(self, timeout: float) -> str | None:
        """One `proc_snapshot.py machine` probe through the wrapper, whatever shell the remote login runs: the POSIX
        one-liner first, then `python -c` / `python3 -c` with the skill's shell-neutral body (a Windows sshd runs
        cmd.exe, where the one-liner fails). The form that printed MACHINE-SAMPLE is tried first next time. An
        unreachable target (rc 124 / 255) tries no other form. -> the output, None when nothing could run."""
        payload = self._payload_b64()
        if payload is None:
            return None
        try:
            skill = str(self.repo_root / "skills" / "debug" / "live_capture")
            if skill not in sys.path:
                sys.path.insert(0, skill)
            import liveness  # the shell-neutral `python -c` body lives with the probe it runs
            body = liveness.HOP_PY
        except (ImportError, AttributeError):
            body = None
        forms = [f for f in self._MACHINE_FORMS if f == "posix" or body]
        if self._form in forms:
            forms.remove(self._form)
            forms.insert(0, self._form)
        out: str | None = None
        for form in forms:
            arg = self._wrap("machine") if form == "posix" else f'{form} -c "{body}"'
            try:
                rc, text = _run_gpu_exec(self.exec_wrapper, arg, self.repo_root, input_bytes=payload,
                                         timeout=timeout, track=False, env=self._probe_env())
            except OSError:
                return out
            if re.search(r"^MACHINE-SAMPLE \{", text or "", re.M):
                self._form = form
                return text
            if rc == 124:
                return None
            out = text
            if rc == 255:  # ssh: the target is not reachable, no other form can help
                break
        return out

    def _remote(self, sub_args: str, dest: Path, with_server_log: bool) -> dict:
        payload = self._payload_b64()
        if payload is None:
            return {"status": "refused", "reason": "no-script", "summary": ""}
        try:
            skill = str(self.repo_root / "skills" / "debug" / "live_capture")
            if skill not in sys.path:
                sys.path.insert(0, skill)
            import stacks  # the skill's own bundle reader (no second parser)
        except ImportError:
            return {"status": "failed", "reason": "no-script", "summary": ""}
        extra = ""
        if with_server_log:
            declared = self._declared_logs(self._case_log_text())
            if declared:
                extra = f" --server-log {shlex.quote(declared[0])}"
        arg = self._wrap(f'{sub_args} --stdout-bundle --budget {self.budget}{extra} --out "$d/out"')
        try:
            dest.mkdir(parents=True, exist_ok=True)
            rc, out = _run_gpu_exec(self.exec_wrapper, arg, self.repo_root, input_bytes=payload,
                                    timeout=self.budget + 10, track=False, env=self._probe_env())
            if rc == 124:
                return {"status": "failed", "reason": "capture-timeout", "summary": ""}
            written = stacks.split_bundle(out, dest)
        except (OSError, ValueError):
            return {"status": "failed", "reason": "capture-error", "summary": ""}
        res = _parse_capture_out(out)
        res["summary"] = str(dest / "summary.json") if "summary.json" in written else ""
        return res

    def _hang(self, pid: int) -> dict:
        return self._remote(f"hang --case-tag {shlex.quote(self.tag)}", self.cap_dir, True)

    def _gpu(self) -> dict:
        return self._remote(f"gpu --since {self.start_epoch} --case-tag {shlex.quote(self.tag)}",
                            self.cap_dir / "gpu", False)

    def _side_logs(self, output: str, cwd: Path) -> list[tuple[str, str]]:
        """The declared remote server log: the hang bundle's tail, else one bounded `tail -c 65536` exec call."""
        declared = self._declared_logs(output)
        if not declared:
            return []
        tail = self.cap_dir / "server-log-tail.txt"
        if not tail.is_file():
            try:
                rc, out = _run_gpu_exec(self.exec_wrapper, f"tail -c 65536 {shlex.quote(declared[0])}", self.repo_root,
                                        timeout=30, track=False)
                if rc == 0 and out:
                    self.cap_dir.mkdir(parents=True, exist_ok=True)
                    tail.write_text(out, encoding="utf-8")
            except OSError:
                return []
        try:
            return [(f"{declared[0]} (tail)", tail.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n"))]
        except OSError:
            return []


# --- engine moment dump + TIMEOUT-SIGNAL (plan.md 17.2, 17.4, 17.14; D37 D42 D46) -----------------------------
# The engine prints `[laiath] DEADLINE-MISS site=<s> pid=<n> ...` and a `[laiath] MOMENT` block when a bounded wait
# times out. After every case process end (run and exec, every outcome) the harness extracts those blocks from the
# case log and every declared server log: one `CAPTURE kind=moment` line, the blocks saved under `<capture dir>/moment/`.
# The signal set is the one constant below: the engine's DEADLINE-MISS token, or a product-wide `<name>_timeouts=<n>`
# counter (n > 0); the harness never reads a feature's own log line. The scan regexes need a token boundary: a signal
# starts at line start or after whitespace or `]`, so fixture text echoed inside quotes, backticks or an escaped string
# is no signal (R80).
_MOMENT_SIG_PATTERN = r"\[laiath\] DEADLINE-MISS|[a-z0-9_]+_timeouts=[1-9][0-9]*"
_MOMENT_KEEP_PATTERN = _MOMENT_SIG_PATTERN + r"|\[laiath\] MOMENT"  # lines kept from a scanned text (grep -E form too)
_MOMENT_RETAIN_PATTERN = re.compile(_MOMENT_KEEP_PATTERN)
_MOMENT_LINE_RE = re.compile(r"(?<![^\s\]])\[laiath\] (DEADLINE-MISS|MOMENT-ROW|MOMENT-END|MOMENT)(?=\s|$)(.*)")
_MOMENT_HEAD_RE = re.compile(r"\s+site=([a-z0-9_.]+)(?:\s+pid=(\d+))?")
_MOMENT_STATS_RE = re.compile(r"(?<![^\s\]])([a-z0-9_]+_timeouts)=[1-9][0-9]*")
_TIMEOUT_EXIT_RCS = (124, 137, 143, -9, -15)
_TIMEOUT_DRIVER_RE = re.compile(r"^\[case\] TIMEOUT\b[^\n]*", re.M)


def _moment_scan(text: str) -> list[dict]:
    """Pure: the signal and moment blocks of `text` -> entries `{site, pid, signal, status, reason, rows, complete,
    stats, lines}` in order of appearance. Keyed on (pid, site) (a MOMENT line without `pid=` matches the latest open
    entry of its site), so interleaved blocks of two sites or pids never merge; a foreign line inside a block is
    ignored. `status` is None (DEADLINE-MISS with no MOMENT yet), `ok` or `failed`; `complete` = MOMENT-END seen.
    A `<name>_timeouts=<n>` counter on any other line is a `stats:<name>` signal entry (no block)."""
    entries: list[dict] = []
    stats_seen: set[str] = set()

    def new(site: str, pid: str | None, signal: bool, line: str, stats: bool = False) -> dict:
        e = {"site": site, "pid": pid, "signal": signal, "status": None, "reason": "", "rows": 0, "complete": False,
             "stats": stats, "lines": [line] if line else []}
        entries.append(e)
        return e

    def find(site: str, pid: str | None, want_open: bool) -> dict | None:
        for e in reversed(entries):
            if e["site"] != site or (pid is not None and e["pid"] != pid):
                continue
            if want_open and e["status"] is None and not e["stats"]:
                return e
            if not want_open and e["status"] is not None and not e["complete"]:
                return e
        return None

    for raw in text.splitlines():
        line = raw.rstrip("\r")
        m = _MOMENT_LINE_RE.search(line)
        if m is None:
            ms = _MOMENT_STATS_RE.search(line)
            if ms is not None and ms.group(1) not in stats_seen:
                stats_seen.add(ms.group(1))
                new(f"stats:{ms.group(1)}", None, True, line, stats=True)
            continue
        kind, rest = m.group(1), m.group(2)
        h = _MOMENT_HEAD_RE.match(rest)
        if h is None:
            continue
        site, pid = h.group(1), h.group(2)
        if kind == "DEADLINE-MISS":
            new(site, pid, True, line)
        elif kind == "MOMENT":
            e = find(site, pid, True) or new(site, pid, False, "")
            st, rs = re.search(r"\bstatus=(\w+)", rest), re.search(r"\breason=(\S+)", rest)
            e["status"] = "ok" if st and st.group(1) == "ok" else "failed"
            e["reason"] = rs.group(1) if rs else ("" if e["status"] == "ok" else "malformed")
            e["lines"].append(line)
        else:
            e = find(site, pid, False)
            if e is not None:
                e["lines"].append(line)
                if kind == "MOMENT-ROW":
                    e["rows"] += 1
                else:
                    e["complete"] = True
    return entries


def _moment_dedupe(entries: list[dict]) -> list[dict]:
    """The signal entries of one scan, one per DEADLINE-MISS line (the same line relayed in the case log and printed in
    a server log counts once, keeping the copy that has the fuller block) and one per stats counter name."""
    out: list[dict] = []
    seen: dict[str, int] = {}
    for e in entries:
        if not e["signal"]:
            continue
        key = e["site"] if e["stats"] else e["lines"][0]
        j = seen.get(key)
        if j is None:
            seen[key] = len(out)
            out.append(e)
        elif (e["status"] is not None, e["complete"]) > (out[j]["status"] is not None, out[j]["complete"]):
            out[j] = e
    return out


def _moment_summary(entries: list[dict], declared: int, unreadable: list[str]) -> dict:
    """The CAPTURE kind=moment fields of the signal `entries` (plan.md 17.4 / 17.14): status ok|partial|failed|unknown
    (None = nothing to report), reason (the first that applies: engine, engine-failed:<site>:<token>, truncated:<site>,
    server-log-unreadable:<path>, no-dump-after-signal:<site|stats:<name>>, no-server-log-declared), counts, sites."""
    good = [e for e in entries if e["status"] == "ok" and e["complete"]]
    # a `*_timeouts=N` stats counter is a summary of the misses, not a dump request: with a dump present it is not missing
    bad = [e for e in entries if e not in good and not (good and e["stats"])]
    sites: list[str] = []
    for e in entries:
        if e["site"] not in sites:
            sites.append(e["site"])
    out = {"status": None, "reason": "-", "signals": len(entries), "moments": len(good), "sites": ",".join(sites) or "-"}
    if not entries:
        if unreadable:
            out.update(status="unknown", reason=f"server-log-unreadable:{unreadable[0]}")
        return out
    if not bad:
        out.update(status="ok", reason="engine")
        return out
    failed = next((e for e in bad if e["status"] == "failed"), None)
    trunc = next((e for e in bad if e["status"] == "ok"), None)
    dm = next((e for e in bad if e["status"] is None and not e["stats"]), None)
    if failed is not None:
        reason, status = f"engine-failed:{failed['site']}:{failed['reason']}", "failed"
    elif trunc is not None:
        reason, status = f"truncated:{trunc['site']}", "failed"
    elif unreadable:
        reason, status = f"server-log-unreadable:{unreadable[0]}", "unknown"
    elif dm is not None:
        reason, status = f"no-dump-after-signal:{dm['site']}", "failed"
    elif not declared and not good:
        reason, status = "no-server-log-declared", "unknown"
    else:
        reason, status = f"no-dump-after-signal:{bad[0]['site']}", "unknown"
    out.update(status="partial" if good else status, reason=reason)
    return out


def _moment_remote_logs(cap: "_RemoteCapture", declared: list[str], repo_root: Path) -> tuple[list[str], list[str]]:
    """The signal / MOMENT lines of every declared remote server log, whole file, in one bounded exec call (plan.md
    17.14); `_RemoteCapture._side_logs` keeps its own 64 KiB tail. -> (kept lines, unreadable paths); a failed wrapper
    call names the first declared path."""
    loop = (f"for f in {' '.join(shlex.quote(p) for p in declared)}; do echo \"== $f\"; "
            f"test -r \"$f\" || {{ echo \"UNREADABLE $f\"; continue; }}; "
            f"grep -h -E {shlex.quote(_MOMENT_KEEP_PATTERN)} \"$f\"; done; :")
    try:
        rc, out = _run_gpu_exec(cap.exec_wrapper, loop, repo_root, timeout=30, track=False)
    except OSError:
        return [], [declared[0]]
    lines: list[str] = []
    unreadable: list[str] = []
    for ln in out.replace("\r\n", "\n").splitlines():
        if ln.startswith("UNREADABLE "):
            unreadable.append(ln[len("UNREADABLE "):].strip())
        elif not ln.startswith("== "):
            lines.append(ln)
    if rc != 0 and not unreadable:
        unreadable.append(declared[0])
    return lines, unreadable


def _moment_collect(output: str, cap: "_Capture | None", repo_root: Path, log_path: Path,
                    skip_remote: bool = False) -> dict | None:
    """After the case process ended (every outcome): scan the case log text `output` and every declared server log
    (local: each file streamed whole, only signal / MOMENT lines kept; remote: `_moment_remote_logs`) ->
    `{entries, summary, dir, dir_rel}`. A scan error never changes the outcome (None)."""
    try:
        keep = _MOMENT_RETAIN_PATTERN.search
        parts = ["\n".join(ln for ln in output.splitlines() if keep(ln))]
        unreadable: list[str] = []
        if isinstance(cap, _RemoteCapture):
            declared = cap._declared_logs(output)
            if declared and not skip_remote:
                lines, unreadable = _moment_remote_logs(cap, declared, repo_root)
                parts.append("\n".join(lines))
            n_declared = len(declared)
        else:
            paths = _server_log_paths(output, repo_root)
            n_declared = len(paths)
            for p in paths:
                try:
                    with p.open("r", encoding="utf-8", errors="replace") as f:
                        parts.append("\n".join(ln.rstrip("\r\n") for ln in f if keep(ln)))
                except OSError:
                    unreadable.append(cap._rel(p) if cap is not None else p.as_posix())
        entries = _moment_dedupe(_moment_scan("\n".join(parts)))
        cap_dir = cap.cap_dir if cap is not None else log_path.with_name(log_path.stem + "-capture")
        mdir = cap_dir / "moment"
        return {"entries": entries, "summary": _moment_summary(entries, n_declared, unreadable), "dir": mdir,
                "dir_rel": cap._rel(mdir) if cap is not None else mdir.as_posix()}
    except Exception as exc:  # evidence extraction never changes an outcome
        print(f"validation_status: moment scan failed: {exc}", file=sys.stderr)
        return None


def _moment_emit(moment: dict | None, log_path: Path, non_pass: bool) -> dict | None:
    """Print (and append to the case log) the `CAPTURE kind=moment` line and save the complete blocks as
    `<capture dir>/moment/moment-<n>.txt`. A signal always emits; an unreadable declared log alone emits only on a
    non-PASS run (DA-26: no signal and nothing unreadable -> no line, no dir). -> the record field
    `{status, reason, signals, moments, dir}`, None when nothing is emitted."""
    if not moment:
        return None
    s = moment["summary"]
    if s["status"] is None or (s["signals"] == 0 and not non_pass):
        return None
    n = 0
    for e in moment["entries"]:
        if not e["complete"] or e["status"] is None:
            continue
        n += 1
        try:
            moment["dir"].mkdir(parents=True, exist_ok=True)
            (moment["dir"] / f"moment-{n}.txt").write_text("\n".join(e["lines"]) + "\n", encoding="utf-8")
        except OSError:
            pass
    line = (f"[validation_status] CAPTURE kind=moment status={s['status']} dir={moment['dir_rel']} reason={s['reason']} "
            f"signals={s['signals']} moments={s['moments']} sites={s['sites']}")
    with log_path.open("a", encoding="utf-8") as log_f:
        log_f.write(f"\n{line}\n")
    print(line, flush=True)
    return {"status": s["status"], "reason": s["reason"], "signals": s["signals"], "moments": s["moments"],
            "dir": moment["dir_rel"]}


def _timeout_signals(output: str, exit_code: int | None, harness_killed: bool) -> list[dict]:
    """D46: the structured timeout signals of an ended case. `source=driver`: a case-log line starting `[case] TIMEOUT`
    (prose such as "timed out" never matches). `source=exit`: the process ended by itself with 124 / 137 / 143 / -9 / -15
    (never after the harness's own cap or stuck kill)."""
    out: list[dict] = []
    m = _TIMEOUT_DRIVER_RE.search(output)
    if m is not None:
        out.append({"source": "driver", "line": m.group(0).rstrip("\r")[:120]})
    if not harness_killed and exit_code in _TIMEOUT_EXIT_RCS:
        out.append({"source": "exit", "rc": exit_code})
    return out


def _watch_logs(proc: subprocess.Popen, log_path: Path, cwd: Path, on_devlost: Any,
                stop: threading.Event, last_scan: list) -> None:
    """Watcher thread body: every 1 s read the new bytes of the case log and of each `SERVER_LOG <path>` file it
    declares (own read handle); the first `_DEVLOST_RE` line calls `on_devlost(proc)` once. Never kills."""
    files: dict[Path, dict] = {log_path: {"off": 0, "buf": ""}}

    def scan() -> bool:
        for path in list(files):
            st = files[path]
            try:
                with open(path, "rb") as f:
                    f.seek(st["off"])
                    data = f.read()
            except OSError:
                continue
            if not data:
                continue
            st["off"] += len(data)
            lines = (st["buf"] + data.decode("utf-8", errors="replace")).split("\n")
            st["buf"] = lines.pop()
            if path == log_path:
                for ln in lines:
                    m = _SERVER_LOG_RE.match(ln)
                    if m:
                        declared = Path(m.group(1).strip())
                        declared = declared if declared.is_absolute() else cwd / declared
                        files.setdefault(declared, {"off": 0, "buf": ""})
            if any(_DEVLOST_RE.search(ln) for ln in lines + [st["buf"]]):
                return True
        return False

    try:
        while True:
            stopped = stop.wait(1.0)
            if stopped and not last_scan[0]:
                return
            if scan():
                on_devlost(proc)
                return
            if stopped:
                return
    except Exception:
        return


class _StuckStop(Exception):
    """Raised inside `_exec_logged`'s wait loop when the liveness sampler reached a stuck verdict."""


def _wait_or_stuck(proc: subprocess.Popen, timeout: float | None, stuck: threading.Event) -> int:
    """`proc.wait(timeout)` in 0.5 s slices; raises `_StuckStop` when `stuck` is set while the process lives."""
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        if stuck.is_set() and proc.poll() is None:
            raise _StuckStop()
        left = None if deadline is None else deadline - time.monotonic()
        if left is not None and left <= 0:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        try:
            return proc.wait(timeout=0.5 if left is None else min(0.5, left))
        except subprocess.TimeoutExpired:
            continue


_LIVENESS_FILE = "liveness.json"
_LIVENESS_LOCK = threading.Lock()


def _liveness_cfg() -> dict:
    """Plan K5 tunables (read per case; an invalid value falls back to its default)."""
    def num(name: str, default: float, lo: float) -> float:
        try:
            v = float(os.environ.get(name, ""))
        except ValueError:
            return default
        return v if v >= lo else default

    # basis: one sample costs one /proc walk (or one exec call remote); 30 s keeps remote calls <= 2/min
    interval = num("LAIATH_LIVENESS_INTERVAL_S", 30.0, 1.0)
    return {
        "interval": interval,
        # basis: about 10 min of silence is normal for a long build or model load (build-75 observation)
        "quiet": max(num("LAIATH_LIVENESS_QUIET_S", 600.0, 2 * interval), 2 * interval),
        # basis: two captures far enough apart that a moving computation changes its threads or frames
        "confirm": num("LAIATH_LIVENESS_CONFIRM_S", 120.0, 1.0),
        # basis: SIGKILL of a D-state thread can take seconds; the reap wait is bounded
        "cleanup_wait": num("LAIATH_CLEANUP_WAIT_S", 60.0, 1.0),
        # basis: `_target_check` already caps one probe at 60 s
        "target": max(num("LAIATH_LIVENESS_TARGET_S", 60.0, interval), interval),
    }


_CAP_FACTOR_DEFAULT = 3.0  # basis: prd R1 example max(3 x est_min, est_min + 30 min), scope D2
_CAP_MARGIN_MIN_DEFAULT = 30.0  # basis: same example; the margin covers a short est_min that runs long


def _default_cap_s(case: dict, explicit_s: float | None, lite_case_min: object = None) -> tuple[float | None, str]:
    """K1: the wall-clock cap of one case run -> (cap seconds | None, basis). A caller `--timeout` wins; else
    `60 * max(F * est, est + M)` from a numeric `est_min > 0` (F = LAIATH_CAP_FACTOR default 3, M =
    LAIATH_CAP_MARGIN_MIN default 30; an unset, non-numeric or <= 0 value falls back to the default); else uncapped.
    The cap ends a case INCONCLUSIVE at most, never FAIL (the clock alone is no hang verdict)."""
    if explicit_s is not None:
        return explicit_s, "caller --timeout"
    if isinstance(lite_case_min, (int, float)) and not isinstance(lite_case_min, bool) and lite_case_min > 0:
        return float(60 * lite_case_min), f"lite time_cap.case_min={lite_case_min:g}"
    est = case.get("est_min")
    if isinstance(est, bool) or not isinstance(est, (int, float)) or not est > 0:
        return None, "no-est_min"

    def knob(name: str, default: float) -> tuple[float, str]:
        raw = os.environ.get(name)
        try:
            v = float(raw) if raw is not None else default
        except ValueError:
            v = -1.0
        if v > 0 and v != float("inf"):
            return v, ""
        return default, f" ({name}={raw!r} invalid -> default {default:g})"

    f, f_note = knob("LAIATH_CAP_FACTOR", _CAP_FACTOR_DEFAULT)
    m, m_note = knob("LAIATH_CAP_MARGIN_MIN", _CAP_MARGIN_MIN_DEFAULT)
    cap = max(1, int(round(60 * max(f * est, est + m))))
    return float(cap), f"est_min={est:g} max({f:g}x, +{m:g}min){f_note}{m_note}"


def _iso_utc(t: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if t is None else t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_liveness(task_dir: Path, target: str, block: dict, pending_add: dict | None = None) -> None:
    """`<task>/liveness.json` (plan K8): set one target block, optionally add a `cleanup_pending` entry. Never raises."""
    path = task_dir / _LIVENESS_FILE
    with _LIVENESS_LOCK:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict) or data.get("schema") != "laiath.liveness/v1":
            data = {"schema": "laiath.liveness/v1", "targets": {}, "cleanup_pending": []}
        if not isinstance(data.get("targets"), dict):
            data["targets"] = {}
        if not isinstance(data.get("cleanup_pending"), list):
            data["cleanup_pending"] = []
        data["updated"] = _iso_utc()
        data["targets"][target] = block
        if pending_add:
            data["cleanup_pending"].append(pending_add)
        _atomic_json(path, data)


def _snap_call(cap: _Capture, tail: list[str], timeout: float = 30.0) -> str | None:
    """One read-only `proc_snapshot.py` probe (`sample` / `reap` / `machine`) -> its output, None when it could not
    run or timed out. Local: the `_Capture` prefix in its own process group; remote: the exec payload (untracked,
    bounded), whose wrapper failure text simply carries no result line."""
    if isinstance(cap, _RemoteCapture):
        rc, out = cap._exec_py(" ".join(shlex.quote(t) for t in tail), timeout)
        return None if rc in (124, 127) else out
    kw: dict[str, Any] = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    try:
        p = subprocess.Popen([*(cap.prefix or []), *tail], cwd=cap.repo_root, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    except OSError:
        return None
    try:
        out_b, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(p)
        try:
            p.communicate(timeout=5)
        except (subprocess.SubprocessError, OSError):
            pass
        return None
    return out_b.decode("utf-8", errors="replace")


def _reap_call(cap: _Capture, tag: str, listed: list[tuple[int, str]], wait: float) -> tuple[str, list[int]]:
    """`reap` of a case tag + `pid:start` list through the capture's probe path -> ("clean"|"survivors", pids).
    A reap call that itself failed never claims clean (K7)."""
    tail = ["reap", "--case-tag", tag]
    if listed:
        tail += ["--pids", ",".join(f"{pid}:{st}" for pid, st in listed)]
    tail += ["--wait", str(wait)]
    out = _snap_call(cap, tail, timeout=wait + 30)
    m = re.search(r"LIVENESS-REAP status=(\w+) pids=(\S+)", out or "")
    if m and m.group(1) == "clean":
        return "clean", []
    if m:
        return "survivors", [int(x) for x in m.group(2).split(",") if x.isdigit()]
    return "survivors", [pid for pid, _ in listed]


def _pending_update(task_dir: Path, add: dict | None = None, drop_target: str | None = None) -> None:
    """Edit `liveness.json` `cleanup_pending` (plan K7/K8) atomically: drop one target's entries and/or add one.
    Never touches the target blocks; never raises."""
    path = task_dir / _LIVENESS_FILE
    with _LIVENESS_LOCK:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict) or data.get("schema") != "laiath.liveness/v1":
            data = {"schema": "laiath.liveness/v1", "targets": {}, "cleanup_pending": []}
        pend = data.get("cleanup_pending") if isinstance(data.get("cleanup_pending"), list) else []
        if drop_target is not None:
            pend = [e for e in pend if not (isinstance(e, dict) and e.get("target") == drop_target)]
        if add:
            pend.append(add)
        data["cleanup_pending"] = pend
        data["updated"] = _iso_utc()
        _atomic_json(path, data)


class _Liveness:
    """Evidence-based liveness of one `cmd_run` case (plan K3/K4/K6/K7): a sampler thread, never a timeout FAIL.

    One `proc_snapshot.py sample` per interval (through the `_Capture` prefix, so `LAIATH_CAPTURE_CMD` stubs it;
    a remote gpu-target case samples by case tag through the exec payload, a failed call is a null sample).
    Output, I/O or GPU-cycle growth is progress; once the quiet window reaches QUIET_S it captures evidence
    (`evidence-<n>` dirs) and asks `liveness_judge.judge`. Only a stuck kind ends the case (the stop event joins
    `_exec_logged`'s kill branch); anything else is `suspect` / `quiet-progressing` and the case runs on. A cap
    (`--timeout`) always takes ONE hang capture before the kill (also while output / I/O / GPU cycles moved: a
    busy-spin after DEVICE_LOST looks like progress) and is judged only when quiet >= QUIET_S at the cap. A remote case also watches the target (K6): two
    consecutive non-ok TARGET kinds, or a reboot, end it as `target-down` (never FAIL, no capture)."""

    def __init__(self, cap: _Capture, task_dir: Path, case_id: str, tag: str, log_path: Path, series_path: Path,
                 target: str, remote: bool = False) -> None:
        self.cap, self.task_dir, self.case_id, self.tag = cap, task_dir, case_id, tag
        self.log_path, self.series_path, self.target = log_path, series_path, target
        self.cfg = _liveness_cfg()
        self.interval, self.quiet_s, self.confirm_s = self.cfg["interval"], self.cfg["quiet"], self.cfg["confirm"]
        self.remote = remote
        self.judge_mod: Any = None
        if cap.prefix is not None:
            try:
                skill = str(cap.repo_root / "skills" / "debug" / "live_capture")
                if skill not in sys.path:
                    sys.path.insert(0, skill)
                import liveness_judge
                self.judge_mod = liveness_judge
            except ImportError:
                self.judge_mod = None
        self.active = self.judge_mod is not None
        self.stuck_event = threading.Event()
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self.recs: list[dict] = []          # {"t": wall epoch, "sample": K1 dict | None}
        self.state = "progressing"
        self.reason: str | None = None
        self.moved: list[str] = []          # signals of the last progress sample (`out` / `io` / `gpuc`): the TIMEOUT line
        self.suspect_windows = 0            # K1: consecutive evidence windows that ended suspect (0 on `_reset`)
        self.cap_s: int | None = None       # K1: the case cap, set by `cmd_run` (None = uncapped)
        self.started = time.time()
        self.verdict: dict | None = None    # set by the sampler or the cap path; valid only when the tree was killed
        self.final_stuck: dict | None = None
        self.cleanup: dict | None = None
        self.evidence: list[str] = []       # rel dirs of every evidence capture
        self.n_ev = 0
        self.quiet_idx = 0
        self.quiet_t = time.time()
        self.step_due = self.quiet_t + self.quiet_s
        self.window_e1: dict | None = None  # the E1 summary of the current quiet window
        self.last_block: dict | None = None
        self._decl: list = []
        self._decl_off = 0
        self._decl_buf = ""
        self._series_rel = cap._rel(series_path)
        self.target_down = False            # K6: set by `_target_step`; the case is then killed without a capture
        self.rebooted = False
        self.down_tc: tuple | None = None   # the `_target_check` result that declared the target down
        self.fin_tc: tuple | None = None    # the `_target_check` result of `finish` (reused by `cmd_run`)
        self._tc_due = time.time() + self.cfg["target"]
        self._tc_bad = 0
        self._tc_uptime: int | None = None

    # ---- lifecycle
    def start(self, proc: subprocess.Popen) -> None:
        self._proc = proc
        self.cap.pid = proc.pid
        self.started = time.time()
        self._thread = threading.Thread(target=self._guard, daemon=True)
        self._thread.start()

    def _block_extra(self) -> dict:
        """K1 keys of the target block, written with every rebuild (the counter lives on this object, RT-18)."""
        return {"suspect_windows": self.suspect_windows, "cap_s": self.cap_s, "started": int(self.started),
                "quiet_s": self.quiet_s}

    def stop(self) -> None:
        self._halt.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()
        if self.last_block is not None:  # after the case ends the block keeps its last values with `case: null`
            _write_liveness(self.task_dir, self.target, {**self.last_block, "state": self.state,
                                                         "reason": self.reason, "case": None, **self._block_extra()})

    def _guard(self) -> None:
        try:
            self._run()
        except Exception:  # noqa: BLE001 - a sampler fault never kills or fails a case
            pass

    # ---- probes
    def _snap_raw(self, tail: list[str], timeout: float = 30.0) -> str | None:
        return _snap_call(self.cap, tail, timeout)

    def _server_logs(self) -> list:
        """Every `SERVER_LOG <path>` the case log has declared so far (incremental scan; remote: the raw strings)."""
        try:
            with self.log_path.open("rb") as f:
                f.seek(self._decl_off)
                data = f.read()
        except OSError:
            return self._decl
        if data:
            self._decl_off += len(data)
            lines = (self._decl_buf + data.decode("utf-8", errors="replace")).split("\n")
            self._decl_buf = lines.pop()
            text = "\n".join(lines)
            found = self.cap._declared_logs(text) if self.remote else _server_log_paths(text, self.cap.repo_root)
            for p in found:
                if p not in self._decl:
                    self._decl.append(p)
        return self._decl

    def _sample(self, proc: subprocess.Popen) -> dict | None:
        tail = ["sample", "--case-tag", self.tag] if self.remote else ["sample", "--tree", str(proc.pid)]
        last = next((r["sample"] for r in reversed(self.recs) if r["sample"]), None)
        pids = ",".join(f"{p['pid']}:{p['start']}" for p in (last or {}).get("procs", [])
                        if isinstance(p, dict) and isinstance(p.get("pid"), int) and p.get("start"))
        if pids:
            tail += ["--pids", pids]
        if not self.remote:  # a remote case log lives here: `_local_log` adds it to the sample
            tail += ["--log", str(self.log_path)]
        for p in self._server_logs():
            tail += ["--server-log", str(p)]
        out = self._snap_raw(tail)
        m = re.search(r"^LIVENESS-SAMPLE (\{.*\})\s*$", out or "", re.M)
        if not m:
            return None
        try:
            s = json.loads(m.group(1))
        except ValueError:
            return None
        if not isinstance(s, dict):
            return None
        if self.remote:
            self._local_log(s)
        return s

    def _local_log(self, s: dict) -> None:
        """Remote case: the case log is the local exec wrapper's output; its growth is output progress too."""
        try:
            st = self.log_path.stat()
        except OSError:
            return
        if not isinstance(s.get("logs"), dict):
            s["logs"] = {}
        s["logs"][str(self.log_path)] = {"size": st.st_size, "mtime": st.st_mtime}

    def _take(self, proc: subprocess.Popen) -> tuple[dict, dict | None]:
        s = self._sample(proc)
        prev = self.recs[-1]["sample"] if self.recs else None
        sig = self.judge_mod.signals(prev, s) if self.recs else None
        rec = {"t": time.time(), "sample": s}
        self.recs.append(rec)
        return rec, sig

    # ---- state machine
    def _reset(self, now: float) -> None:
        self.quiet_idx, self.quiet_t = len(self.recs) - 1, now
        self.step_due = now + self.quiet_s
        self.window_e1 = None
        self.suspect_windows = 0

    def _note(self, sig: dict | None, now: float) -> bool:
        """Progress bookkeeping of one new sample; True when output / I/O / GPU cycles moved (quiet timer reset)."""
        if sig is None:
            return False
        if sig["out"]:
            self.state, self.reason = "progressing", None
            self.moved = [k for k in ("out", "io", "gpuc") if sig[k]]
            self._reset(now)
            return True
        if sig["io"] or sig["gpuc"]:
            self.state, self.reason = "quiet-progressing", None
            self.moved = [k for k in ("out", "io", "gpuc") if sig[k]]
            self._reset(now)
            return True
        if sig["cpu"] and now - self.quiet_t < self.quiet_s:
            self.state = "quiet-progressing"
        return False

    def _series(self, rec: dict, sig: dict | None) -> None:
        """One series line `{t, state, sig, sample}` (+ `reason`)."""
        line = {"t": rec["t"], "state": self.state, "sig": sig, "sample": rec["sample"], "reason": self.reason}
        try:
            self.series_path.parent.mkdir(parents=True, exist_ok=True)
            with self.series_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _decided(self) -> None:
        """The state after an evidence step: a series line without a sample and the updated target block."""
        self._series({"t": time.time(), "sample": None}, None)
        if self.last_block is not None:
            self.last_block = {**self.last_block, "state": self.state, "reason": self.reason, **self._block_extra()}
            _write_liveness(self.task_dir, self.target, self.last_block)

    def _emit(self, rec: dict, sig: dict | None) -> None:
        """The series line of one sample and the `liveness.json` target block."""
        self._series(rec, sig)
        gd = None
        if len(self.recs) >= 2:
            try:
                a = self.recs[-2]["sample"]["gpu_client"]["cycles"]
                b = self.recs[-1]["sample"]["gpu_client"]["cycles"]
                gd = b - a if isinstance(a, int) and isinstance(b, int) else None
            except (TypeError, KeyError):
                gd = None
        s = sig or {}
        self.last_block = {"last_sample": _iso_utc(rec["t"]), "state": self.state, "case": self.case_id,
                           "cpu_delta_s": s.get("cpu_s"), "gpu_delta": gd, "gpu_device_busy": s.get("gpud"),
                           "out_delta_b": s.get("out_b"), "series": self._series_rel, "reason": self.reason,
                           **self._block_extra()}
        _write_liveness(self.task_dir, self.target, self.last_block)

    def _target_step(self, now: float) -> bool:
        """Plan K6 (remote cases): every TARGET_S one `_target_check`. Two consecutive non-ok kinds, a changed boot id
        or a lower uptime than the previous check -> target-down (stop event set: the case is killed, no capture).
        True when the target was just declared down."""
        if now < self._tc_due:
            return False
        self._tc_due = now + self.cfg["target"]
        tc = _target_check(track=False)
        if tc is None:
            return False
        kind, uptime = tc[0], tc[1]
        reboot = _boot_changed(tc) is not None or (
            uptime is not None and self._tc_uptime is not None and uptime < self._tc_uptime)
        if uptime is not None:
            self._tc_uptime = uptime
        self._tc_bad = self._tc_bad + 1 if kind != "ok" else 0
        if not (reboot or self._tc_bad >= 2):
            return False
        self.target_down, self.rebooted, self.down_tc = True, reboot, tc
        self.state, self.reason = "target-down", "rebooted" if reboot else f"target-{kind}"
        self.stuck_event.set()
        self._decided()
        return True

    def _tick(self, proc: subprocess.Popen) -> tuple[dict, dict | None, bool]:
        rec, sig = self._take(proc)
        if self.remote and self._target_step(rec["t"]):
            return rec, sig, True  # progress=True: an evidence step in flight stops, `_run` returns
        return rec, sig, self._note(sig, rec["t"])

    def _run(self) -> None:
        proc = self._proc
        assert proc is not None
        rec, sig, _ = self._tick(proc)
        self._emit(rec, sig)
        while not self._halt.wait(self.interval):
            if proc.poll() is not None or self.target_down:
                return
            rec, sig, progress = self._tick(proc)
            self._emit(rec, sig)
            if self.target_down:
                return
            if not progress and rec["t"] >= self.step_due:
                stuck = self._step(proc)
                self._decided()
                if stuck:
                    return

    def _window(self) -> list:
        return [r["sample"] for r in self.recs[self.quiet_idx:]]

    def _evidence(self, proc: subprocess.Popen) -> dict:
        """One hang capture of the live tree into `evidence-<n>` -> its parsed `summary.json` ({} when none)."""
        cap = self.cap
        with cap.lock:
            self.n_ev += 1
            d = cap.cap_dir / f"evidence-{self.n_ev}"
            if self.remote:
                res = cap._remote(f"hang --case-tag {shlex.quote(self.tag)}", d, True)
            else:
                res = cap._call(["hang", "--tree", str(proc.pid), "--out", str(d), "--budget", str(cap.budget)])
            cap._record("hang", res, dir=cap._rel(d))
            self.evidence.append(cap._rel(d))
        if not res.get("summary"):
            return {}
        p = Path(res["summary"])
        try:
            data = json.loads((p if p.is_absolute() else cap.repo_root / p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _cpu_moving(self) -> bool:
        w = self._window()
        sigs = [self.judge_mod.signals(a, b) for a, b in zip(w, w[1:])]
        return bool(sigs) and sigs[-1]["cpu"] is True

    def _step(self, proc: subprocess.Popen) -> bool:
        """One evidence step (plan K4): E1 [, confirm window, E2], judge. True only on a stuck verdict."""
        moving = self._cpu_moving()
        c1 = self._evidence(proc)
        c2: dict | None = None
        rec, sig, progress = self._tick(proc)
        self._emit(rec, sig)
        if progress:
            return False
        if moving:
            end = time.time() + self.confirm_s
            while True:
                if self._halt.wait(self.interval) or proc.poll() is not None:
                    return False
                rec, sig, progress = self._tick(proc)
                self._emit(rec, sig)
                if progress:
                    return False
                if time.time() >= end:
                    break
            c2 = self._evidence(proc)
            rec, sig, progress = self._tick(proc)
            self._emit(rec, sig)
            if progress:
                return False
        return self._decide(proc, c1, c2)

    def _decide(self, proc: subprocess.Popen, c1: dict, c2: dict | None) -> bool:
        res = self.judge_mod.judge(self._window(), c1, c2)
        if proc.poll() is not None:  # the process exited meanwhile: its exit code decides, not this verdict
            return False
        if res["kind"]:
            return self._stuck(proc, res)
        now = time.time()
        self.reason = res["reason"]
        if res["reason"] in ("frames-moved", "progress"):
            self.state = "quiet-progressing"
            self._reset(now)
        else:
            self.state = "suspect"
            self.suspect_windows += 1
            self.step_due = now + self.quiet_s
            self.window_e1 = c1
        return False

    def _stuck(self, proc: subprocess.Popen, res: dict) -> bool:
        """Stuck verdict: GPU dump while the tree is alive (evidence before any kill), then the stop event."""
        cap = self.cap
        cap.pid = proc.pid
        with cap.lock:
            g = cap._gpu()
            if cap.records:
                cap.records[-1]["gpu"] = g["status"]
                if g.get("summary"):
                    cap.records[-1]["gpu_summary"] = cap._rel(g["summary"])
        self.state, self.reason = "stuck", res["reason"]
        self.verdict = {"kind": res["kind"], "reason": res["reason"], "cpu": res["cpu"], "gpuc": res["gpuc"],
                        "gpud": res["gpud"], "series": self._series_rel, "captures": list(self.evidence)}
        self.stuck_event.set()
        return True

    def on_timeout(self, proc: subprocess.Popen) -> None:
        """The `--timeout` cap, called BEFORE the kill. ONE hang capture always (unless a stuck / device-lost capture
        exists): a busy-spin after DEVICE_LOST counts as progress, and the tree dies next, so the attach costs the
        case nothing. The cap is judged only when quiet >= QUIET_S, else the case ends INCONCLUSIVE (never FAIL on
        the clock alone). An exception still leaves a `hang` record (`capture-error`)."""
        cap = self.cap
        cap.pid = proc.pid
        n_rec = len(cap.records)
        try:
            self._halt.set()
            if self._thread is not None:
                self._thread.join()
            if self.verdict is not None:
                return
            with cap.lock:
                cap.timeout_started = True
            try:
                if cap.devlost is not None:  # stacks of the device-lost capture already exist (RT-09)
                    return
                quiet = time.time() - self.quiet_t >= self.quiet_s
                moving = self._cpu_moving()
                c = self._evidence(proc)
                rec, sig, progress = self._tick(proc)
                self._emit(rec, sig)
                if progress or not quiet or proc.poll() is not None:
                    return
                c1, c2 = (self.window_e1, c) if (moving and self.window_e1) else (c, None)
                res = self.judge_mod.judge(self._window(), c1, c2)
                self.reason = res["reason"]
                if res["kind"]:
                    self._stuck(proc, res)
                else:
                    self.state = "suspect"
                self._decided()
            finally:
                cap.timeout_done = True
        except Exception:  # noqa: BLE001 - evidence never changes the outcome by raising
            cap.timeout_done = True
            if not any(r["kind"] == "hang" for r in cap.records[n_rec:]):
                try:
                    cap._record("hang", {"status": "failed", "reason": "capture-error"})
                except Exception:  # noqa: BLE001
                    pass

    # ---- after the run
    def finish(self, killed: bool) -> tuple[dict | None, dict | None]:
        """After `_exec_logged`: (stuck record, cleanup record). A killed tree is reaped and verified (plan K7)."""
        self.final_stuck = None if self.target_down else (self.verdict if killed else None)  # never FAIL (K6)
        if killed:
            self.cleanup = self._reap_after_down() if self.target_down else self._reap()
        return self.final_stuck, self.cleanup

    def _listed(self) -> list[tuple[int, str]]:
        last = next((r["sample"] for r in reversed(self.recs) if r["sample"]), None)
        return [(p["pid"], p["start"]) for p in (last or {}).get("procs", [])
                if isinstance(p, dict) and isinstance(p.get("pid"), int) and p.get("start")]

    def _reap(self) -> dict:
        listed = self._listed()
        status, survivors = _reap_call(self.cap, self.tag, listed, self.cfg["cleanup_wait"])
        if status == "survivors" and self.last_block is not None:
            _write_liveness(self.task_dir, self.target, {**self.last_block, "case": None},
                            {"target": self.target, "tag": self.tag, "pids": survivors, "case": self.case_id,
                             "at": _iso_utc(), "starts": [f"{pid}:{st}" for pid, st in listed]})
        return {"status": status, "survivors": survivors}

    def _reap_after_down(self) -> dict:
        """K7 after target-down: reap only once `_target_check` is ok again; else the tree stays `cleanup_pending`
        (the next `cmd_run` on this target reaps it first) and the record says survivors."""
        tc = _target_check(track=False)
        self.fin_tc = tc
        if tc is not None and tc[0] == "ok":
            return self._reap()
        listed = self._listed()
        pids = [pid for pid, _ in listed]
        _pending_update(self.task_dir, add={"target": self.target, "tag": self.tag, "pids": pids,
                                            "case": self.case_id, "at": _iso_utc(),
                                            "starts": [f"{pid}:{st}" for pid, st in listed]})
        return {"status": "survivors", "survivors": pids}

    def emit(self, log_path: Path) -> None:
        """STUCK and CLEANUP lines, appended to the case log and printed (after the CAPTURE lines)."""
        lines: list[str] = []
        v = self.final_stuck
        if v is not None:
            last_dir = v["captures"][-1] if v["captures"] else "-"
            lines.append(f"[validation_status] STUCK kind={v['kind']} reason={v['reason']} cpu={v['cpu']} "
                         f"gpuc={v['gpuc']} gpud={v['gpud']} series={v['series']} capture={last_dir}")
        if self.cleanup is not None:
            sv = ",".join(str(p) for p in self.cleanup["survivors"]) or "-"
            lines.append(f"[validation_status] CLEANUP status={self.cleanup['status']} pids={sv}")
        if not lines:
            return
        with log_path.open("a", encoding="utf-8") as log_f:
            log_f.write("\n" + "\n".join(lines) + "\n")
        for ln in lines:
            print(ln, flush=True)


def _reap_pending(task_dir: Path, repo_root: Path, target: str, exec_wrapper: str | None) -> tuple[bool, list[int]]:
    """Plan K7 pre-check at the start of `cmd_run`: reap the `cleanup_pending` entries of this target first.
    -> (True, []) when there was nothing to reap or every entry is gone (entries dropped); else (False, survivors)."""
    try:
        data = json.loads((task_dir / _LIVENESS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True, []
    pend = [e for e in (data.get("cleanup_pending") if isinstance(data, dict) else None) or []
            if isinstance(e, dict) and e.get("target") == target]
    if not pend:
        return True, []
    cap_dir = task_dir / RUNS_DIR / "cleanup-pending"
    if target == "gpu" and exec_wrapper and exec_wrapper != "local":
        cap: _Capture = _RemoteCapture(repo_root, cap_dir, int(time.time()), "", exec_wrapper, "", Path(os.devnull))
    else:
        cap = _Capture(repo_root, cap_dir, int(time.time()), "")
    wait = _liveness_cfg()["cleanup_wait"]
    survivors: list[int] = []
    for e in pend:
        listed: list[tuple[int, str]] = []
        for item in e.get("starts") or []:
            pid, _sep, start = str(item).partition(":")
            if pid.isdigit() and start:
                listed.append((int(pid), start))
        status, left = _reap_call(cap, str(e.get("tag") or ""), listed, wait)
        if status != "clean":
            survivors += left or [int(x) for x in e.get("pids") or [] if isinstance(x, int)]
    if survivors:
        return False, survivors
    _pending_update(task_dir, drop_target=target)
    return True, []


def _iso_parse(text: Any) -> float | None:
    try:
        return datetime.strptime(str(text), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _machine_file(out: str | Path | None = None) -> Path:
    """Plan K10: `--out`, else `$LAIATH_MACHINE_LIVENESS`, else `<repo>/.laiath/.machine-liveness.json`."""
    if out:
        return Path(out)
    env = os.environ.get("LAIATH_MACHINE_LIVENESS")
    return Path(env) if env else get_repo_root() / ".laiath" / ".machine-liveness.json"


def _machine_file_stale(path: Path, now: float | None = None) -> bool:
    """Missing / unreadable / no machine entry, or the newest `last_sample` older than 3 x `interval_s` (90 s when
    `interval_s` is missing): no live writer (plan K8)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    machines = data.get("machines") if isinstance(data, dict) else None
    stamps = [_iso_parse(m.get("last_sample")) for m in (machines or {}).values() if isinstance(m, dict)]
    stamps = [t for t in stamps if t is not None]
    if not stamps:
        return True
    iv = data.get("interval_s")
    limit = 3 * float(iv) if isinstance(iv, (int, float)) and iv > 0 else 90.0
    return (time.time() if now is None else now) - max(stamps) > limit


def _machine_target_file(out: Path, box: str | None = None) -> Path:
    """`<out>.target.json` (primary, unchanged name) or `<out>.target.<slug>.json` (a secondary box): the GPU target a
    live `validation_status.py run` publishes for the machine writer."""
    if sweep_state.role(box) == sweep_state.PRIMARY:
        return Path(str(out) + ".target.json")
    return Path(str(out) + ".target." + sweep_state.box_slug(str(box)) + ".json")


def _machine_target_publish(out: Path) -> None:
    """A run whose `LAIATH_GPU_EXEC` is a remote wrapper publishes its `LAIATH_GPU_*` env with its pid (file of its own
    box), so a writer started without that env (the local monitor's watcher) samples the machine the cases run on."""
    w = os.environ.get("LAIATH_GPU_EXEC")
    if not w or w == "local":
        return
    env = {k: v for k, v in os.environ.items() if k.startswith("LAIATH_GPU_")}
    _atomic_json(_machine_target_file(out, _current_box()), {"pid": os.getpid(), "at": _iso_utc(), "env": env})


def _read_target_file(path: Path) -> dict[str, str]:
    """The `LAIATH_GPU_*` env of a target file while its run pid lives and names a remote wrapper, else {}."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    env = d.get("env") if isinstance(d, dict) else None
    pid = d.get("pid") if isinstance(d, dict) else None
    if not isinstance(env, dict) or not isinstance(pid, int):
        return {}
    env = {k: str(v) for k, v in env.items() if isinstance(k, str) and k.startswith("LAIATH_GPU_")}
    w = env.get("LAIATH_GPU_EXEC")
    if not w or w == "local" or not _pid_alive(pid):
        return {}
    return env


def _machine_target_env(out: Path, box: str | None = None) -> dict[str, str]:
    """The published `LAIATH_GPU_*` env of `box` while its run pid lives and names a remote wrapper, else {}. The
    primary file of an older writer whose env names a non-primary box is not the primary's (RT-35)."""
    env = _read_target_file(_machine_target_file(out, box))
    if env and sweep_state.role(box) == sweep_state.PRIMARY:
        named = (env.get(gpu_target.BOX_ENV) or "").strip()
        if named and named != gpu_target.PRIMARY:
            return {}
    return env


def _machine_target_envs(out: Path) -> dict[str, dict[str, str]]:
    """Every live per-box (secondary) target file `<out>.target.<slug>.json` -> {box named by its env: env}."""
    res: dict[str, dict[str, str]] = {}
    out = Path(out)
    try:
        files = sorted(out.parent.glob(out.name + ".target.*.json"))
    except OSError:
        return res
    for f in files:
        env = _read_target_file(f)
        box = (env.get(gpu_target.BOX_ENV) or "").strip()
        if env and box and box != gpu_target.PRIMARY:
            res[box] = env
    return res


def _current_task_dir(repo_root: Path) -> Path | None:
    """This session's task dir (session pointer via the env sid; legacy `.current-task` only without one), or None
    when unset or not a dir. Never raises."""
    try:
        from common.paths import get_current_task, session_id
        v = get_current_task(repo_root, session_id())
        if not v:
            return None
        v = str(v).replace("\\", "/").strip()
        if not v:
            return None
        p = Path(v)
        p = p if p.is_absolute() else repo_root / p
        return p if p.is_dir() else None
    except Exception:
        return None


def _watch_target_env(repo_root: Path, out: Path) -> dict[str, str]:
    """A live run's published target wins, else the current task's recorded remote target."""
    pub = _machine_target_env(out)
    if pub:
        return pub
    td = _current_task_dir(repo_root)
    if td is None:
        return {}
    try:
        return dict(gpu_target.remote_env(td))
    except Exception:
        return {}


@contextlib.contextmanager
def _env_overlay(env: dict[str, str], pop_others: bool = False):
    """`env` set in os.environ for the block, the previous values restored after. `pop_others`: every `LAIATH_GPU_*`
    key of os.environ absent from `env` is removed for the block too (RT-41)."""
    keys = set(env)
    if pop_others:
        keys |= {k for k in os.environ if k.startswith("LAIATH_GPU_")}
    saved = {k: os.environ.get(k) for k in keys}
    for k in keys:
        if k not in env:
            os.environ.pop(k, None)
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _machine_watch_loop(repo_root: Path, out: Path, interval: float, stop: threading.Event,
                        until_pid: int | None = None, follow_published: bool = False,
                        note: Any = None) -> bool:
    """Plan K10 writer: every `interval` s one machine sample of `local` and, when `LAIATH_GPU_EXEC` is a remote
    wrapper (else, only for the standalone `machine-watch` with `follow_published`, while a live run publishes one
    in `<out>.target.json`, else the current task's `gpu-target.json` remote record), of `gpu` (exec payload form, 30 s) plus `_target_check()`; the in-process
    `_RunSampler` never follows a published target (it would set `LAIATH_GPU_*` in the run's own `os.environ`); the
    file is rewritten atomically with `interval_s`, every entry's `last_sample` stamped at the write ("this writer is
    live": stale still means no live writer).

    One writer per file: an OS lock on `<out>.lock` (dropped by the OS when the holder dies). A writer that finds the
    lock busy STANDS BY, it does not exit: no sample, every `min(interval, 1)` s it retries the lock, ends (False)
    on `stop` or, checked at most once per `interval`, when `until_pid` is gone, and takes over when the lock frees
    (so a writer that ends hands over to one that is still wanted). `note("standby")` is called once on the first
    busy lock, `note("takeover")` once when it then gets the lock. -> False only when it never held the lock.

    The remote leg (remote sample + `_target_check`) runs in its own daemon thread, at most one in flight, so no
    write waits for it; a gpu entry with fewer than two finished legs, or whose newest leg finished more than
    `2 * interval` s ago, is written as `remote sample pending <n> s` (unreachable form, never stale). The first
    sample is primed 1 s later so the first write already holds deltas. Read-only probes; ends on `stop` or when
    `until_pid` is gone (after at least one write)."""
    try:
        skill = str(repo_root / "skills" / "debug" / "live_capture")
        if skill not in sys.path:
            sys.path.insert(0, skill)
        import liveness_judge
    except ImportError:
        return True
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(str(out) + ".lock", os.O_RDWR | os.O_CREAT)
    except OSError:
        return True
    held = False
    try:
        interval = max(1.0, float(interval))
        if not _infra_try_lock(lock_fd):
            if note is not None:
                note("standby")
            poll = min(interval, 1.0)
            next_pid = time.monotonic()
            while True:
                if until_pid is not None and time.monotonic() >= next_pid:
                    if not _pid_alive(until_pid):
                        return False
                    next_pid = time.monotonic() + interval
                if stop.wait(poll):
                    return False
                if _infra_try_lock(lock_fd):
                    break
            if note is not None:
                note("takeover")
        held = True
        wrapper = os.environ.get("LAIATH_GPU_EXEC")
        static_remote = bool(wrapper) and wrapper != "local"
        local = _Capture(repo_root, out.parent, int(time.time()), "")

        def remote_cap(w: str | None) -> _RemoteCapture | None:
            return _RemoteCapture(repo_root, out.parent, int(time.time()), "", w, "", Path(os.devnull)) if w else None

        idle_pct = liveness_judge.idle_pct()  # K5: invalid / out-of-range -> default 5.0

        def sample(cap: _Capture) -> dict | None:
            text = cap.machine_sample(30.0) if isinstance(cap, _RemoteCapture) else _snap_call(cap, ["machine"], 30.0)
            m = re.search(r"^MACHINE-SAMPLE (\{.*\})\s*$", text or "", re.M)
            try:
                d = json.loads(m.group(1)) if m else None
            except ValueError:
                d = None
            return d if isinstance(d, dict) else None

        slots: dict[str, tuple] = {}  # key -> newest finished remote leg (wrapper, sample, target check, monotonic finish)

        def leg(jobs: list) -> None:
            """One thread: the remote keys in sequence (the env overlay mutates os.environ, so legs never overlap)."""
            for key, w, cap, env, pop in jobs:
                try:
                    with _env_overlay(env, pop_others=pop):
                        s = sample(cap)
                        tc_leg = _target_check(track=False)
                except Exception:  # noqa: BLE001 - a failed leg is an unreachable sample, never a dead writer
                    s, tc_leg = None, None
                slots[key] = (w, s, tc_leg, time.monotonic())

        def entry(stamp: str, blk: dict, host: dict, reachable: bool, tc_t: Any,
                  box: str | None = None, role: str | None = None) -> dict:
            gpus = blk.get("gpus")
            return {
                "last_sample": stamp, "reachable": reachable, "target": tc_t, "box": box, "role": role,
                "uptime_s": blk.get("uptime_s") if blk.get("uptime_s") is not None else host.get("uptime_s"),
                "cpu_busy_pct": blk.get("cpu_busy_pct"), "cpu_state": blk.get("cpu_state") or "unknown",
                "load1": blk.get("load1"), "gpus": gpus if isinstance(gpus, list) else [],
                "gpu_reason": blk.get("gpu_reason") or "",
                "npus": blk.get("npus") if isinstance(blk.get("npus"), list) else [],
                "os": blk.get("os"), "via": blk.get("via"), "host_reason": blk.get("host_reason") or "",
                "dut": blk.get("dut") if isinstance(blk.get("dut"), dict) else None,
                "dut_reason": blk.get("dut_reason") or "",
                "cpu_name": host.get("cpu_name"),
                "boot_id": host.get("boot_id"),
                "gpu_mem": blk.get("gpu_mem") if isinstance(blk.get("gpu_mem"), list) else None,
                "gpu_mem_reason": blk.get("gpu_mem_reason") or "",
            }

        leg_th: threading.Thread | None = None
        leg_t0 = 0.0
        states: dict[str, dict] = {}

        def remote_specs() -> tuple[dict, str | None]:
            """key -> (wrapper, env overlay, pop_others, box) for every remote box, primary (`gpu`) first; and the
            name of the box whose exec is `local` (the `local` entry's box)."""
            if static_remote:
                return {"gpu": (wrapper, {}, False, _current_box() or gpu_target.PRIMARY)}, None
            if not follow_published:
                return {}, None
            td = _current_task_dir(repo_root)
            try:
                bx = dict(gpu_target.boxes(td)) if td is not None else {}
            except Exception:  # noqa: BLE001
                bx = {}
            specs: dict[str, tuple] = {}
            pub = _machine_target_env(out)
            if pub:
                prim, pop = pub, True
            else:
                prim, pop = {}, False
                if td is not None:
                    try:
                        prim = dict(gpu_target.remote_env(td))
                    except Exception:  # noqa: BLE001
                        prim = {}
            if prim.get("LAIATH_GPU_EXEC"):
                specs["gpu"] = (prim["LAIATH_GPU_EXEC"], prim, pop, gpu_target.PRIMARY)
            files = _machine_target_envs(out)
            local_box = None
            for name in list(bx) + [n for n in files if n not in bx]:
                if name == gpu_target.PRIMARY:
                    if (bx.get(name) or {}).get("LAIATH_GPU_EXEC") == "local":
                        local_box = name
                    continue
                env = files.get(name) or bx.get(name) or {}
                w = env.get("LAIATH_GPU_EXEC")
                if w == "local":
                    local_box = name
                    continue
                if w:
                    specs[f"gpu:{name}"] = (w, env, True, name)
            return specs, local_box

        prev_local: dict | None = None
        first = True
        while True:
            specs, local_box = remote_specs()
            for k in [k for k in states if k not in specs]:
                states.pop(k, None)
                slots.pop(k, None)
            for k, spec in specs.items():
                st = states.get(k)
                if st is None or st["w"] != spec[0]:  # a new target: its older results are dropped
                    slots.pop(k, None)
                    states[k] = {"w": spec[0], "cap": remote_cap(spec[0]), "prev": None, "blk": {}, "host": {},
                                 "reach": False, "tc": None, "done": 0.0, "n": 0, "seen": None}
            if specs and (leg_th is None or not leg_th.is_alive()):
                jobs = [(k, sp[0], states[k]["cap"], dict(sp[1]), sp[2]) for k, sp in specs.items()]
                leg_t0 = time.monotonic()
                leg_th = threading.Thread(target=leg, args=(jobs,), daemon=True)
                leg_th.start()
            cur_local = sample(local)
            blk_local = liveness_judge.machine_delta(prev_local, cur_local, idle_pct)
            prev_local = cur_local
            stamp = _iso_utc()
            lbox = local_box or gpu_target.PRIMARY
            machines: dict[str, dict] = {
                "local": entry(stamp, blk_local, (cur_local or {}).get("host") or {}, cur_local is not None, None,
                               lbox, sweep_state.role(lbox))}
            for k, (w, _env, _pop, bname) in specs.items():
                st = states[k]
                res = slots.get(k)
                if res is not None and res is not st["seen"]:
                    st["seen"] = res
                    if res[0] == st["w"]:  # a result of an older wrapper (the target changed) is dropped
                        st["blk"] = liveness_judge.machine_delta(st["prev"], res[1], idle_pct)
                        st["prev"] = res[1]
                        st["host"] = (res[1] or {}).get("host") or {}
                        st["reach"], st["tc"], st["done"] = res[1] is not None, res[2], res[3]
                        st["n"] += 1
                role = sweep_state.role(bname)
                # pending bound (RT-39): 2 x interval + 90 s (30 s sample cap + 60 s target check) per remote key
                if st["n"] < 2 or time.monotonic() - st["done"] > 2 * interval + 90 * len(specs):
                    busy = leg_th is not None and leg_th.is_alive()
                    why = f"remote sample pending {int(time.monotonic() - leg_t0)} s" if busy else "remote sample pending"
                    machines[k] = entry(stamp, {"cpu_state": "unknown", "gpu_reason": why, "host_reason": why},
                                        {}, False, None, bname, role)
                else:
                    machines[k] = entry(stamp, st["blk"], st["host"], st["reach"],
                                        st["tc"][0] if st["tc"] is not None else None, bname, role)
            if first:  # prime: the first write must already hold deltas
                first = False
                if stop.wait(min(interval, 1.0)):
                    return True
                continue
            _atomic_json(out, {"schema": "laiath.machine-liveness/v1", "updated": _iso_utc(), "writer_pid": os.getpid(),
                               "interval_s": interval, "machines": machines})
            if until_pid is not None and not _pid_alive(until_pid):
                return True
            if stop.wait(interval):
                return True
    finally:
        if held:
            _infra_unlock(lock_fd)
        os.close(lock_fd)


def _machine_watch_popen(argv: list, env: dict) -> Any:
    """Launch the `machine-watch` child (test seam; same flags as `local_monitor.start_machine_watch`)."""
    kw: dict = {"stdin": subprocess.DEVNULL, "env": env}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return subprocess.Popen(argv, **kw)


class _RunSampler:
    """Plan K10 D4: the in-process machine writer of a `cmd_run` / `cmd_run_many` / `exec` process, started whenever
    none runs in this process; `LAIATH_RUN_SAMPLER=0` opts out. It does not look at the file first: when another
    writer holds the lock it STANDS BY (silent, no sample) and takes over when that writer ends, so the machine data
    stays fresh whichever writer started first; `stop()` ends the stand-by within one poll (<= 1 s). A daemon thread:
    never blocks, delays or fails a run."""

    _live: "_RunSampler | None" = None

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.stop_ev = threading.Event()
        self.thread: threading.Thread | None = None
        self.child: Any = None  # multi-box: the `machine-watch` child that samples every box

    @classmethod
    def maybe_start(cls, repo_root: Path, task_dir: Path | None = None) -> "_RunSampler | None":
        if os.environ.get("LAIATH_RUN_SAMPLER") == "0" or (cls._live is not None and cls._live.alive()):
            return None
        try:
            out = _machine_file()
            _machine_target_publish(out)  # a live writer without the GPU env still samples this run's target
            samp = cls(repo_root)
            multi = False
            if task_dir is not None:
                try:
                    multi = len(gpu_target.boxes(task_dir)) > 1
                except Exception:  # noqa: BLE001
                    multi = False
            if multi:  # RT-36: one follow-mode child samples every box; no in-process loop
                argv = [sys.executable, str(Path(__file__).resolve()), "machine-watch", "--until-pid", str(os.getpid())]
                env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_GPU_")}
                samp.child = _machine_watch_popen(argv, env)
            else:
                interval = _liveness_cfg()["interval"]
                samp.thread = threading.Thread(target=samp._run, args=(out, interval), daemon=True)
                samp.thread.start()
        except Exception:  # noqa: BLE001 - the sampler never changes a run
            return None
        cls._live = samp
        return samp

    def alive(self) -> bool:
        if self.child is not None:
            try:
                return self.child.poll() is None
            except Exception:  # noqa: BLE001
                return False
        return self.thread is not None and self.thread.is_alive()

    def _run(self, out: Path, interval: float) -> None:
        try:
            _machine_watch_loop(self.repo_root, out, interval, self.stop_ev)
        except Exception:  # noqa: BLE001
            pass

    def stop(self) -> None:
        self.stop_ev.set()
        if self._live is self:
            _RunSampler._live = None


def cmd_machine_watch(args: argparse.Namespace) -> int:
    """`machine-watch [--out P] [--interval S] [--until-pid PID]` (plan K10): write the machine-level CPU / GPU
    liveness file until `--until-pid` is gone or SIGTERM. A writer that finds the file's lock held STANDS BY (it logs
    `another writer is live for <out>; standing by`), takes over when the holder ends (`took over <out>`), and exits 0
    without writing when `--until-pid` is gone or on SIGTERM first."""
    repo_root = get_repo_root()
    out = _machine_file(args.out)
    interval = args.interval if args.interval is not None else _liveness_cfg()["interval"]
    if interval < 1:
        print("machine-watch: --interval must be >= 1", file=sys.stderr)
        return 1
    stop = threading.Event()
    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, lambda _n, _f: stop.set())
            except (ValueError, OSError):
                pass
    def note(kind: str) -> None:
        print(f"machine-watch: another writer is live for {out}; standing by" if kind == "standby"
              else f"machine-watch: took over {out}", flush=True)

    _machine_watch_loop(repo_root, out, interval, stop, args.until_pid, follow_published=True, note=note)
    return 0


def _exec_logged(
    cmd: str, log_path: Path, cwd: Path, timeout: float | None, on_start: Any = None,
    *, on_timeout: Any = None, on_devlost: Any = None, env: dict | None = None, liveness: Any = None,
) -> tuple[int, bool, float]:
    """Run `bash -c cmd` with stdout+stderr straight to `log_path`; -> (exit_code, timed_out, secs).

    Linux: started through `_leader` (survives SIGKILL of the worker, see its docstring). Windows: the bash
    process is created suspended, assigned to a KILL_ON_JOB_CLOSE Job object, then resumed. `on_start(pid, start)`
    is called once the case process exists (the marker's `child_pid` / `child_start`). `on_timeout(proc)` runs on
    a timeout BEFORE the tree is killed; `on_devlost(proc)` runs once from a watcher thread (never kills) on the
    first device-lost line of the case log or of a `SERVER_LOG <path>` file it names; `env` goes to Popen
    (`CASE_BUILD_ENV` is forced into it, over the caller's value). `liveness` (a `_Liveness`) is started once
    the case exists; its stuck stop-event joins the timeout kill branch (no `on_timeout` call: the evidence is
    already captured) and `timed_out` is then True."""
    env = {**(os.environ if env is None else env), **CASE_BUILD_ENV}
    # Resolve bash via PATH explicitly: on Windows, CreateProcess searches
    # System32 before PATH, so a bare "bash" can hit WSL's bash.exe instead
    # of Git Bash.
    bash = shutil.which("bash") or "bash"
    argv = [bash, "-c", cmd]
    script_path: str | None = None
    if sys.platform == "win32" and len(cmd) > _WIN_BASH_ARG_MAX:
        # Git Bash (MSYS runtime) truncates a command-line argument at ~8K chars, so a long `-c` cmd (e.g. the
        # at-base inlined perf runner) arrives cut off ("unexpected EOF while looking for matching"). Same cmd,
        # read from a script file instead of argv.
        fd, script_path = laiath_tmp.mkstemp(prefix="vstatus-cmd-", suffix=".sh")
        with os.fdopen(fd, "wb") as f:
            f.write(cmd.encode("utf-8"))
        argv = [bash, Path(script_path).as_posix()]
    popen_kwargs: dict[str, Any] = {}
    job = None
    if sys.platform == "win32":
        job = _win_job_create()
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | (0x4 if job else 0)  # CREATE_SUSPENDED
    else:
        popen_kwargs["start_new_session"] = True
        if sys.platform.startswith("linux"):
            argv = [sys.executable, str(Path(__file__).resolve()), "_leader", str(os.getpid()), "--", *argv]

    start = time.monotonic()
    timed_out = False
    # Output goes straight to the log file (never the terminal, no in-memory
    # pipe): a pipe would make a timeout wait on grandchildren (cargo, test
    # binaries) that still hold it open.
    try:
        with log_path.open("wb") as log_f:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                **popen_kwargs,
            )
            if job:
                _win_job_adopt(job, proc)
            _CASE_PROC["proc"] = proc
            child_start = _proc_start(proc.pid)
            _note_child(proc.pid, child_start, "case")
            if on_start is not None:
                on_start(proc.pid, child_start)
            stop_watch = threading.Event()
            last_scan = [True]
            watcher = None
            if on_devlost is not None:
                watcher = threading.Thread(
                    target=_watch_logs, args=(proc, log_path, cwd, on_devlost, stop_watch, last_scan), daemon=True)
                watcher.start()
            if liveness is not None:
                liveness.start(proc)
            try:
                if liveness is None:
                    exit_code = proc.wait(timeout=timeout)
                else:
                    exit_code = _wait_or_stuck(proc, timeout, liveness.stuck_event)
            except (subprocess.TimeoutExpired, _StuckStop) as exc:
                timed_out = True
                if on_timeout is not None and not isinstance(exc, _StuckStop):
                    try:
                        on_timeout(proc)  # evidence while the tree is alive; never changes the outcome
                    except Exception:
                        pass
                last_scan[0] = False  # no device-lost scan of a tree we are about to kill
                stop_watch.set()
                _kill_tree(proc)
                exit_code = -1
            finally:
                stop_watch.set()
                if watcher is not None:
                    watcher.join()  # the watcher's capture calls are bounded by LAIATH_CAPTURE_BUDGET + 10 s
                if liveness is not None:
                    liveness.stop()  # sampler calls are bounded (30 s each, capture budget + 10 s)
                _CASE_PROC.pop("proc", None)
                _note_child(0, "", "case")
    finally:
        if job:
            if not timed_out:  # a finished case leaves its stragglers as before; only a killed worker kills them
                _win_job_kill_on_close(job[0], job[2], False)
            job[0].CloseHandle(job[2])
        if script_path:
            try:
                os.unlink(script_path)
            except OSError:
                pass
    return exit_code, timed_out, round(time.monotonic() - start, 1)


def _build_profile_target(repo_root: Path) -> Path:
    """`$CARGO_TARGET_DIR` (relative: to the repo root) else `<repo>/laiath/target`."""
    tgt = os.environ.get("CARGO_TARGET_DIR")
    return (repo_root / tgt) if tgt else repo_root / "laiath" / "target"


def _build_profile_note(target: Path) -> str | None:
    """Note text when the line-tables stamp of an EXISTING target dir is missing, differs, or an external
    build touched `release/` after it (`previous=none|<value>|external`); None otherwise. Nothing is created."""
    if not target.is_dir():
        return None
    now = CASE_BUILD_ENV["CARGO_PROFILE_RELEASE_DEBUG"]
    stamp = target / _BUILD_PROFILE_STAMP
    try:
        prev = stamp.read_text(encoding="utf-8").strip()
        stamp_mtime = stamp.stat().st_mtime
    except OSError:
        prev, stamp_mtime = "none", None
    if prev == now and stamp_mtime is not None:
        prev = ""
        try:
            with os.scandir(target / "release") as it:
                for e in it:
                    if ((e.is_file() and Path(e.name).suffix in ("", ".exe")) or e.name == ".fingerprint") \
                            and e.stat().st_mtime > stamp_mtime:
                        prev = "external"
                        break
        except OSError:
            pass
        if not prev:
            return None
    return f"[validation_status] BUILD-PROFILE-NOTE target={target.as_posix()} previous={prev} now={now}"


def _build_profile_stamp(target: Path) -> None:
    """After the case run: record the profile this target dir was last built with (existing dirs only)."""
    if target.is_dir():
        try:
            (target / _BUILD_PROFILE_STAMP).write_text(CASE_BUILD_ENV["CARGO_PROFILE_RELEASE_DEBUG"], encoding="utf-8")
        except OSError:
            pass


def _share_rewrite(
    cmd: str, memo: dict, stamp: dict, case_id: str, runs_dir: Path,
    repo_root: Path, timeout: float | None, *, task_dir: Path,
) -> tuple[str, list[str], float, float]:
    """Plan 8k: replace whitelisted producer segments of `cmd` by a replay of one shared execution.

    -> (cmd, shared log paths, sum of used producer secs, secs of producers this call executed).
    Unsafe/unmatched/failed -> (cmd, [], 0.0, executed secs). Sharing stops at the first segment that
    is not a leading `set -o pipefail; ` or a chain of accepted producer segments (ordering, FIX9).
    """
    if _SHARE_UNSAFE_RE.search(cmd):
        return cmd, [], 0.0, 0.0
    matches = list(_SHARE_PRODUCER_RE.finditer(cmd))
    if not matches:
        return cmd, [], 0.0, 0.0
    env_hash = hashlib.sha256(repr(sorted(os.environ.items())).encode("utf-8", "replace")).hexdigest()
    tool_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    used: dict[str, tuple[str, int, float]] = {}
    pieces: list[tuple[int, int, str]] = []
    triggered = 0.0
    prev_end: int | None = None
    for m in matches:
        gap = cmd[: m.start(1)] if prev_end is None else cmd[prev_end : m.start(1)]
        if gap not in (("", "set -o pipefail; ") if prev_end is None else (" && ", "; ")):
            break
        prev_end = m.end(3)
        producer, rel_script = m.group(1), m.group(2)
        script = repo_root / rel_script
        if rel_script.startswith(("/", "-")) or ".." in rel_script.split("/") or not script.is_file():
            break
        if producer not in used:
            key = (
                producer, stamp.get("commit", ""), stamp.get("tree", ""), stamp.get("fingerprint", ""),
                env_hash, tool_hash,
                hashlib.sha256(script.read_bytes()).hexdigest(),
            )
            entry = memo.get(key)
            if entry is None or case_id in entry["consumers"]:
                ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                log = runs_dir / f"{case_id}-{ts}-shared-{len(memo)}.log"
                prod_env = {k: v for k, v in os.environ.items() if k != "LAIATH_GPU_NO_SHIP"}  # local (RT-95)
                rc, timed_out, secs = _exec_logged(f"{producer} 2>&1", log, repo_root, timeout,
                                                     env=child_env.for_task(task_dir, prod_env))
                triggered += secs
                if timed_out or rc < 0 or rc > 255:
                    break
                try:
                    rel_log = log.relative_to(repo_root).as_posix()
                except ValueError:
                    break
                entry = {"log": rel_log, "rc": rc, "secs": secs, "consumers": set()}
                memo[key] = entry
            entry["consumers"].add(case_id)
            used[producer] = (entry["log"], entry["rc"], entry["secs"])
        rel_log, rc, _secs = used[producer]
        pieces.append((m.start(1), m.end(), f"( cat {shlex.quote(rel_log)}; exit {rc} ) | "))
    if not pieces:
        return cmd, [], 0.0, triggered
    paths = [p for p, _r, _s in used.values()]
    total = sum(s for _p, _r, s in used.values())
    if timeout is not None and timeout - total <= 0:
        return cmd, [], 0.0, triggered
    out = cmd
    for a, b, rep in reversed(pieces):
        out = out[:a] + rep + out[b:]
    return out, paths, total, triggered


def _tracked_edit_outside_tasks(repo_root: Path) -> bool:
    """True when a tracked file outside `.laiath/tasks/` is modified/staged (git failure -> True)."""
    rc, out, _ = _run_git_command(["status", "--porcelain", "--untracked-files=no"], cwd=repo_root)
    if rc != 0:
        return True
    for line in out.splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if path and not path.startswith(".laiath/tasks/"):
            return True
    return False


_PERF_BASE_LINE_RE = re.compile(
    r'^[ \t]*PERF_BASE[ \t]+(?P<metric>[A-Za-z_][\w.]*)=(?P<value>' + _PERF_NUM + r')[ \t\r]*$', re.MULTILINE)


def _inline_perf_runner(exec_cmd: str, repo_root: Path) -> str:
    """At-base only (C-RUNNER-TOKEN, D13/D14): replace the runner path token in `exec_cmd` with a python-side decode
    of the HEAD blob of the runner file (`git show HEAD:<path>`, never the working tree), keeping the interpreter word before it. A base commit that predates the runner has no
    file to run, so the HEAD bytes travel in the cmd.

    Existing entry considered: ship the runner in the base sync / the `_probe_command` shell decode
    (`$(echo <b64> | base64 -d)`). Rejected: a base that predates the runner has no file in its tree (D14), and
    `base64 -d` + `$(...)` is POSIX-only (the runner must also work from a Windows host)."""
    if PERF_RUNNER_TOKEN not in exec_cmd:
        return exec_cmd
    rc, blob, _ = _run_git_command(["show", f"HEAD:{PERF_RUNNER_TOKEN}"], cwd=repo_root)
    if rc != 0:
        return exec_cmd
    b64 = base64.b64encode(blob.encode("utf-8")).decode("ascii")
    code = f"import base64;exec(compile(base64.b64decode('{b64}'),'perf_vs_base.py','exec'))"
    return exec_cmd.replace(PERF_RUNNER_TOKEN, f'-c "{code}"')


def _perf_base_env(task_dir: Path, case_id: str, base_sha: str | None, machine: str | None = None) -> str:
    """Head side of C-BASEVAL: `export LAIATH_PERF_BASE=<shlex-quoted compact JSON>; ` built from the `PERF_BASE
    <metric>=<v>` lines of this case's at-base PASS records whose commit == `base_sha` ({"<metric>": [float, ...]},
    one value per record, record order); "" when `base_sha` is unset or no record/value matches (the runner then prints
    PERF_BASE_MISSING). Records of another case, another sha, a non-PASS or a non-at-base record are ignored, and so
    are records of another machine when `machine` (the head run's record machine) is given: a base measured on one
    box is never a baseline for a head run on another."""
    if not base_sha:
        return ""
    vals: dict[str, list[float]] = {}
    for r in _read_runs(task_dir):
        if (r.get("case") != case_id or not r.get("at_base") or r.get("outcome") != "PASS"
                or r.get("commit") != base_sha or not isinstance(r.get("artifact"), str)
                or (machine is not None and r.get("machine") != machine)):
            continue
        try:
            text = (task_dir / RUNS_DIR / re.split(r"[\\/]", r["artifact"])[-1]).read_text(
                encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in _PERF_BASE_LINE_RE.finditer(text):
            try:
                v = float(m.group("value"))
            except ValueError:
                continue
            if v > 0 and v != float("inf"):
                vals.setdefault(m.group("metric"), []).append(v)
    if not vals:
        return ""
    return f"export LAIATH_PERF_BASE={shlex.quote(json.dumps(vals, separators=(',', ':')))}; "


def _gpu_wrapped_cmd(exec_wrapper: str, case_tag: str, role: str, exec_cmd: str) -> str:
    """The command of a gpu-target run: export-only statements, then the command (`run` and `exec` alike). Export
    statements only before the command (host-helper detection in VS and the CI exec wrapper): the tag lets the capture's
    second exec call find the process (RT-01); no pidfile echo. The build-profile and backtrace names join the tag
    statement (D20; RT-01: still export-only). K6 (RT-S1): a remote run also carries the auto-install switch."""
    wrapped = _gpu_inner_cmd(exec_wrapper, case_tag, role, exec_cmd)
    return wrapped if exec_wrapper == "local" else f"{exec_wrapper} {shlex.quote(wrapped)}"


def _gpu_inner_cmd(exec_wrapper: str, case_tag: str, role: str, exec_cmd: str) -> str:
    """The export statements + role + command text `_gpu_wrapped_cmd` hands the wrapper (the tag included)."""
    build_env = " ".join(f"{k}={v}" for k, v in CASE_BUILD_ENV.items())
    ai_export = _remote_autoinstall_export() if exec_wrapper != "local" else ""
    return (f"export LAIATH_TEST_GPU=1; {_selector_export()}export {build_env} RUST_BACKTRACE=1 RUST_LIB_BACKTRACE=0 "
            f"LAIATH_CASE_TAG={case_tag}; {role}{ai_export}{exec_cmd}")


def _remote_detach_plan(exec_wrapper: str, sync_cmd: str | None, inner: str, case: dict, role: str, exec_cmd: str,
                        tree: str | None, case_tag: str, case_id: str, case_timeout, stamped: bool,
                        raw_cmd: str | None = None):
    """WP2c: route a heavy remote case through `remote_job.py run`. -> (cmd, job_id, deadline_s) when it detaches,
    else None (a skip prints its `REMOTE-DETACH skipped reason=...` line; the foreground path is unchanged)."""
    if os.environ.get("LAIATH_REMOTE_DETACH") == "0" or not _heavy_case(case) or not stamped:
        return None

    def _container(line: str | None) -> bool:
        try:
            toks = shlex.split(line or "")
        except ValueError:
            toks = (line or "").split()
        return any(Path(t).name == "remote_test.py" for t in toks) and "--container" in toks

    reason = None
    if _container(sync_cmd) or _container(exec_wrapper):
        reason = "container"
    elif _host_helper_local(raw_cmd if raw_cmd is not None else inner) != (raw_cmd if raw_cmd is not None else inner):
        reason = "host-helper"
    elif not tree:
        reason = "no-exec-tree"
    if reason:
        print(f"[validation_status] REMOTE-DETACH skipped reason={reason}", flush=True)
        return None
    key = hashlib.sha256(f"{tree}\n{role}\n{exec_cmd}".encode("utf-8")).hexdigest()
    job_id = f"vs-{re.sub(r'[^A-Za-z0-9._-]', '_', case_id)}-{key[:12]}"
    import remote_job
    deadline = None
    if isinstance(case_timeout, (int, float)) and not isinstance(case_timeout, bool):
        d = case_timeout - (2 * remote_job.call_timeout_s() + 20)
        if d >= 5:
            deadline = d
    dl_arg = f" --deadline-s {deadline:g}" if deadline is not None else ""
    rj = shlex.quote((Path(__file__).resolve().parent / "remote_job.py").as_posix())
    # Git Bash rewrites a leading-slash argument of a native exe (python.exe) into a Windows path, so the remote
    # `--cwd /home/...` arrived as `C:/.../git/home/...` (V16 `remote_job: cd failed`); these vars switch that off.
    cmd = (f"MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' {shlex.quote(sys.executable)} {rj} run "
           f"--exec {shlex.quote(exec_wrapper)} "
           f"--id {job_id} --key {key} --cwd {shlex.quote(tree)}{dl_arg} -- {shlex.quote(inner)}")
    print(f"[validation_status] REMOTE-DETACH id={job_id} deadline_s={'none' if deadline is None else f'{deadline:g}'}",
          flush=True)
    return cmd, job_id, deadline


def _make_watch(repo_root: Path, task_dir: Path, runs_dir: Path, name: str, case_id: str, case_tag: str,
                log_path: Path, machine: str, exec_wrapper: str | None, case_cmd_text: str
                ) -> tuple["_Capture", "_Liveness", dict | None]:
    """The capture + liveness pair of one run (`run` and `exec` share it): a local run captures its own process
    tree; a remote exec wrapper runs the case elsewhere, its capture is a second exec call that finds it by tag.
    Capture dir `<runs>/<name>-capture`, liveness series `<runs>/<name>-liveness.jsonl`. -> (cap, live, case_env)."""
    case_env: dict | None = None
    if machine != "gpu" or exec_wrapper == "local":
        cap: _Capture = _Capture(repo_root, runs_dir / f"{name}-capture", int(time.time()), case_cmd_text)
        case_env = dict(os.environ, LAIATH_CASE_TAG=case_tag)
        case_env.setdefault("RUST_BACKTRACE", "1")
        case_env.setdefault("RUST_LIB_BACKTRACE", "0")
        case_env.update(CASE_BUILD_ENV)  # forced over the caller env (D20)
        case_env.pop("LAIATH_GPU_NO_SHIP", None)  # a local case (and the drivers it starts) ships as before (RT-95)
        case_env = child_env.for_task(task_dir, case_env)  # pr-review only: credential-scrubbed env (FIX11a)
        if sys.prefix != sys.base_prefix:  # venv: the case command resolves `python` to this interpreter
            vdir = os.path.dirname(sys.executable)
            parts = [x for x in case_env.get("PATH", "").split(os.pathsep) if x and x != vdir]
            case_env["PATH"] = os.pathsep.join([vdir, *parts])
    else:
        cap = _RemoteCapture(repo_root, runs_dir / f"{name}-capture", int(time.time()), case_cmd_text,
                             exec_wrapper, case_tag, log_path)
        remote_line = child_env.remote_line(task_dir, exec_wrapper or "")
        if remote_line:
            print(remote_line, flush=True)
        # The wrapper ships `$LAIATH_TASK_DIR` (remote_test.py container mode): without it a run with no
        # LAIATH_GPU_SYNC executed the box's stale copy of the task's scenario drivers.
        task_rel, refusal = _ship_task_check(task_dir, repo_root)
        if refusal:  # no run against missing or stale drivers: the line goes in the case log, no record is written
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(refusal + "\n")
            print(refusal, file=sys.stderr, flush=True)
            sys.exit(6)
        if task_rel:
            case_env = dict(os.environ, LAIATH_TASK_DIR=task_rel)
    live = _Liveness(cap, task_dir, case_id, case_tag, log_path, runs_dir / f"{name}-liveness.jsonl",
                     "gpu" if machine == "gpu" else "local", remote=isinstance(cap, _RemoteCapture))
    return cap, live, case_env


def _spawn_and_watch(cmd: str, log_path: Path, repo_root: Path, *, cap: "_Capture | None",
                     live: "_Liveness | None", case_timeout: float | None, cap_s: int | None,
                     case_env: dict | None, on_start: Any = None, after_exec: Any = None,
                     log_note: str | None = None) -> dict:
    """Launch `cmd` with the liveness watch + cap capture and write its evidence lines into `log_path`: the one spawn +
    watch seam of `run` and `exec` (D34). Writes no record. `after_exec` runs once the process ended (a `run` clears
    its marker there); `log_note` is appended to the log before the capture finishes. -> exit_code, timed_out,
    duration_s, stuck_rec, cleanup_rec, tdown, output (the pre-CAPTURE log text), capture_recs, cap_state, cap_moved,
    moment (the scan, emitted by `_moment_emit` once the outcome is known), timeout_signal (first TIMEOUT-SIGNAL
    line, already printed and logged here)."""
    try:
        exit_code, timed_out, duration_s = _exec_logged(
            cmd, log_path, repo_root, case_timeout, on_start=on_start, env=case_env,
            on_timeout=(live.on_timeout if live is not None and live.active else cap.on_timeout if cap else None),
            on_devlost=cap.on_devlost if cap else None,
            liveness=live if live is not None and live.active else None)
    finally:
        if after_exec is not None:
            after_exec()
    stuck_rec: dict | None = None
    cleanup_rec: dict | None = None
    if live is not None and live.active:
        stuck_rec, cleanup_rec = live.finish(timed_out)  # a killed tree is reaped and verified before the next case
    output = log_path.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
    if log_note:
        with log_path.open("a", encoding="utf-8") as log_f:
            log_f.write(f"\n{log_note}\n")
    capture_recs: list[dict] | None = None
    tdown = bool(live is not None and live.target_down)  # K6: killed without a capture, never FAIL
    if cap is not None:
        if not tdown:
            cap.finish(output, exit_code, timed_out, repo_root)
        cap.emit(log_path)  # before the TIMEOUT note; `output` stays the pre-CAPTURE text
        if live is not None and live.active:
            live.emit(log_path)
        capture_recs = cap.records or None
    # D46 / D37: the structured timeout lines and the engine moment blocks, right after the process ended, every
    # outcome, before any early-return branch of the caller (`output` is the pre-append text: no self-match).
    tsigs = _timeout_signals(output, exit_code, timed_out or tdown)
    if tsigs:
        lines = [f"[validation_status] TIMEOUT-SIGNAL source=driver line={s['line']}" if s["source"] == "driver"
                 else f"[validation_status] TIMEOUT-SIGNAL source=exit rc={s['rc']}" for s in tsigs]
        with log_path.open("a", encoding="utf-8") as log_f:
            log_f.write("\n" + "\n".join(lines) + "\n")
        for ln in lines:
            print(ln, flush=True)
    moment = _moment_collect(output, cap, repo_root, log_path, skip_remote=tdown)
    if tdown and stuck_rec is None:  # before a gpu target branch, which records and returns early
        with log_path.open("a", encoding="utf-8") as log_f:
            log_f.write("\n[validation_status] TARGET-DOWN: the GPU target was lost; case killed without a capture\n")
    # K1: the liveness state at the cap names what the case was doing (never a hang verdict from the clock alone).
    cap_state = ("unknown" if live is None or not live.active or not any(r["sample"] for r in live.recs)
                 else live.state)
    cap_moved = ",".join(live.moved) if live is not None and live.active and live.moved else "-"
    if timed_out and stuck_rec is None and not tdown:  # the target-down note is written above
        with log_path.open("a", encoding="utf-8") as log_f:
            log_f.write(f"\n[validation_status] TIMEOUT after {'none' if cap_s is None else cap_s}s "
                        f"state={cap_state} moved={cap_moved}; "
                        f"no stuck evidence; process tree killed\n")
    return {"exit_code": exit_code, "timed_out": timed_out, "duration_s": duration_s, "stuck_rec": stuck_rec,
            "cleanup_rec": cleanup_rec, "tdown": tdown, "output": output, "capture_recs": capture_recs,
            "cap_state": cap_state, "cap_moved": cap_moved, "moment": moment,
            "timeout_signal": tsigs[0] if tsigs else None}


def cmd_exec(args: argparse.Namespace) -> int:
    """`exec <task> --tag <tag> --cap-min <m> [--machine local|gpu] -- <cmd>` (D34): a raw diagnosis run with the same
    liveness watch, cap capture and CAPTURE / STUCK / TIMEOUT lines as `run`, and no record: nothing is written to
    validation-runs.jsonl, validation-status.json, validation-pending.jsonl or validation-status.verify.json. A single
    command word is shell text; several words are quoted and joined. Exit code = the command's rc (1 when it was
    killed at the cap; 6 when refused)."""
    _apply_task_gpu_target(args)
    samp = _RunSampler.maybe_start(get_repo_root(), _args_task_dir(args))
    try:
        return _cmd_exec(args)
    finally:
        if samp is not None:
            samp.stop()


def _cmd_exec(args: argparse.Namespace) -> int:
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return 1
    words = list(args.cmd or [])
    if not words:
        print("validation_status: exec needs a command after `--`", file=sys.stderr)
        return 2
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.tag or ""):
        print("validation_status: exec --tag must be letters, digits, `.`, `_`, `-`", file=sys.stderr)
        return 2
    if not args.cap_min > 0:
        print("validation_status: exec --cap-min must be > 0", file=sys.stderr)
        return 2
    cmd_text = words[0] if len(words) == 1 else shlex.join(words)
    machine = args.machine
    exec_wrapper = os.environ.get("LAIATH_GPU_EXEC") if machine == "gpu" else None
    if machine == "gpu" and not exec_wrapper:
        print("[validation_status] EXEC-REFUSED no-gpu-exec", flush=True)
        return 6
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"exp-{args.tag}-{ts}"
    case_tag = f"{name}-{secrets.token_hex(2)}"
    runs_dir = task_dir / RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / f"{name}.log"
    cap, live, case_env = _make_watch(
        repo_root, task_dir, runs_dir, name, args.tag, case_tag, log_path, machine, exec_wrapper, cmd_text)
    cap_s = max(1, int(round(args.cap_min * 60)))
    live.cap_s = cap_s
    print(f"[validation_status] CAP case={args.tag} cap_s={cap_s} basis=exec --cap-min", flush=True)
    if machine == "gpu":
        cmd = _gpu_wrapped_cmd(exec_wrapper, case_tag, "", cmd_text)
    else:
        cmd = _host_helper_local(cmd_text)
    watched = _spawn_and_watch(
        cmd, log_path, repo_root, cap=cap, live=live, case_timeout=float(cap_s), cap_s=cap_s, case_env=case_env)
    rc = int(watched["exit_code"])
    # D37: the moment dump of the raw run (no record: DA-18); a non-zero rc or a harness kill is non-PASS
    _moment_emit(watched["moment"], log_path, rc != 0 or bool(watched["timed_out"]))
    done = f"EXEC-DONE rc={rc} log={log_path}"
    with log_path.open("a", encoding="utf-8") as log_f:
        log_f.write(f"\n{done}\n")
    print(done, flush=True)
    return rc if rc >= 0 else 1


_PERF_SESSION_BASE_REFUSAL = (
    "validation_status: --at-base is refused in an epic perf session (meta.session: perf): its perf baseline is "
    "the first measurement at the session's start HEAD (no base-commit run)"
)


def _perf_session_task(task_dir: Path) -> bool:
    import task_types
    if (Path(task_dir) / "path-handoff.json").exists():
        return False  # path mode keys on case ownership (_path_session_perf_case)
    return task_types.session_of(task_dir) == "perf"


def _path_owner(task_dir: Path, case: dict):
    """None for a non-path task; else the first (sid, session) owner of the case, or () when unowned."""
    if not (task_dir / "path-handoff.json").exists():
        return None
    import task_types
    owners = task_types.case_session(case)
    return owners[0] if owners else ()


def _path_session_perf_case(task_dir: Path, case: dict) -> bool:
    """True when the task is a path-mode task and the case's first owning session is a perf session."""
    owner = _path_owner(task_dir, case)
    return bool(owner) and owner[1] == "perf"


def _case_base(task_dir: Path, case: dict, args: argparse.Namespace, repo_root: Path | None = None):
    """(sha, stop_text). Path-mode task: only the `start.head` of the case's first owning session; --base and
    $LAIATH_VALIDATION_BASE are ignored (a note prints when set); no fallback (stop_text names the failure).
    Non-path task: `_resolve_required_base` unchanged."""
    cid = case.get("id") if isinstance(case, dict) else None
    owner = _path_owner(task_dir, case)
    if owner is None:
        return _resolve_required_base(args, repo_root if repo_root is not None else task_dir, task_dir), None
    if not owner:
        return None, f"case {cid} has no owning session"
    sid, session = owner
    if getattr(args, "base", None) or os.environ.get("LAIATH_VALIDATION_BASE"):
        note = f"path mode: base from {sid}/{session} start.head; --base/LAIATH_VALIDATION_BASE ignored"
        if note not in _BASE_NOTES_SEEN:
            _BASE_NOTES_SEEN.add(note)
            print(f"validation_status: {note}", file=sys.stderr)
    try:
        h = json.loads((task_dir / "path-handoff.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        h = None
    head = None
    for e in (h.get("stages") if isinstance(h, dict) else None) or []:
        if isinstance(e, dict) and e.get("stage") == sid and e.get("session") == session:
            st = e.get("start")
            head = st.get("head") if isinstance(st, dict) else None
            break
    if not isinstance(head, str) or not head:
        return None, (f"case {cid}: owning session {sid}/{session} has no start in path-handoff.json "
                      f"(re-own the case)")
    return head, None


def _experiment_allows_base(task_dir: Path, case_id: str, value: str | None) -> bool:
    """C5 (RT-3, RT-17): `--experiment <graph>#<exp id>` lifts the perf-session at-base refusal only for a running
    experiment of THIS task's debug-graph*.json that names `--at-base` and this case, used once."""
    def resolve(v) -> tuple[Path, str] | None:
        # The first candidate that exists is the graph the path names; it must lie in THIS task dir.
        if not isinstance(v, str) or "#" not in v:
            return None
        gpath, _, eid = v.rpartition("#")
        if not gpath or not eid:
            return None
        cands = [Path(gpath)] if Path(gpath).is_absolute() else [Path.cwd() / gpath, get_repo_root() / gpath,
                                                                  task_dir / gpath]
        for cand in cands:
            try:
                res = cand.resolve()
                root = task_dir.resolve()
            except OSError:
                continue
            if res.is_file():
                if res.parent == root and fnmatch.fnmatch(res.name, "debug-graph*.json"):
                    return res, eid
                return None
        return None

    target = resolve(value)
    if target is None:
        return False
    graph, exp_id = target
    try:
        data = json.loads(graph.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    exps = data.get("experiments") if isinstance(data, dict) else None
    if not isinstance(exps, list):
        return False
    entry = next((e for e in exps if isinstance(e, dict) and e.get("id") == exp_id), None)
    if entry is None or entry.get("status") != "running":
        return False
    command = str(entry.get("command") or "")
    if "--at-base" not in command or not re.search(rf"(?<![\w-]){re.escape(case_id)}(?![\w-])", command):
        return False
    return not any(r.get("at_base") and r.get("experiment") and (
        r.get("experiment") == value or resolve(r.get("experiment")) == target) for r in _read_runs(task_dir))


def _server_argv_mismatch(argv_line: str, declared_argv, drop_flags=()) -> "str | None":
    """Compare one logged `SERVER_ARGV` line with the case's `server.argv`; None when it matches.
    `drop_flags` (the case's `server.head_only_flags` on a `run --at-base`, HG-009) leave the declared map, so the
    base server must start without them; every other declared flag and value is still compared."""
    try:
        logged_argv = shlex.split(argv_line.strip())
    except ValueError:
        logged_argv = []
    logged_map, logged_dups = _argv_map(logged_argv)
    # YAML may parse unquoted argv values as ints (`--pool-blocks, 256`);
    # the echoed argv is always strings, so compare as strings (same as S3).
    declared_map, _declared_dups = _argv_map(
        [t if isinstance(t, str) else str(t) for t in declared_argv]
    )
    for flag in drop_flags or ():
        declared_map.pop(flag, None)
    # Undeclared launcher flags (--gguf/--host/--port) are noise the
    # resolver never puts in server.argv; drop them from the
    # flag-set/value comparison. logged_dups (below) still ran on the
    # full logged argv, so a duplicated launcher flag is still caught.
    for flag in _LAUNCHER_FLAGS:
        if flag not in declared_map:
            logged_map.pop(flag, None)
    mismatch_detail = None
    if logged_dups:
        mismatch_detail = f"duplicate flag(s) in logged argv: {sorted(set(logged_dups))}"
    elif set(logged_map.keys()) != set(declared_map.keys()):
        mismatch_detail = (
            f"flag set mismatch: logged={sorted(logged_map)} declared={sorted(declared_map)}"
        )
    else:
        for flag, dval in declared_map.items():
            if dval == "*":
                continue
            if _argv_value_matches(logged_map.get(flag), dval):
                continue
            if logged_map.get(flag) != dval:
                mismatch_detail = (
                    f"value mismatch for {flag}: logged={logged_map.get(flag)!r} declared={dval!r}"
                )
                break
    return mismatch_detail


def cmd_run(args: argparse.Namespace) -> int:
    _apply_task_gpu_target(args)
    _gpu_no_ship_env()
    samp = _RunSampler.maybe_start(get_repo_root(), _args_task_dir(args))  # machine liveness (K10) when no writer is live
    try:
        return _cmd_run(args)
    finally:
        if samp is not None:
            samp.stop()


def _pr_review_tree(task_dir: Path) -> tuple[Path | None, str | None]:
    """(intake worktree, None) for a pr-review task whose pinned worktree is at the intake head_sha;
    (None, None) for any other task; (None, "<code> <detail>") when the intake or the worktree is unusable."""
    if not pr_run_env.is_pr_review(task_dir):
        return None, None
    intake = pr_review.load_intake(Path(task_dir)) or {}
    wt, want = intake.get("worktree"), intake.get("head_sha")
    if not wt or not want:
        return None, "intake-missing no pr-intake.json worktree/head_sha; run the R0 intake first"
    repo = Path(str(wt))
    rc, out, _ = _run_git_command(["rev-parse", "HEAD"], cwd=repo) if repo.is_dir() else (1, "", "")
    if rc != 0 or out.strip() != want:
        return None, f"head-mismatch review worktree HEAD is not the pinned PR head {str(want)[:12]}"
    return repo, None


def _pr_enter(task_dir: Path, repo_root: Path, confirm: bool) -> tuple[Path, int | None]:
    """pr-review preamble of run/ra/probe: set the two-roots global, apply the recorded env, check the intake worktree
    (and the run confirm when `confirm`). Returns (measure_root, exit code or None); measure_root is `repo_root` for
    a non-pr-review task (global None, behaviour unchanged)."""
    global _PR_TREES, _PR_BOUND_FOR
    _PR_TREES = None
    _PR_BOUND_FOR = None
    if not pr_run_env.is_pr_review(task_dir):
        return repo_root, None
    pr_run_env.apply(task_dir, os.environ)
    wt, why = _pr_review_tree(task_dir)
    if why:
        print(f"validation_status: REFUSED {why}", file=sys.stderr)
        return repo_root, 6
    if confirm:
        ok, detail = pr_run_env.run_confirmed(task_dir)
        if not ok:
            print(f"validation_status: REFUSED run-unconfirmed: {detail} (pr_preflight.py confirm)", file=sys.stderr)
            return repo_root, 6
    if _rel_task_dir(task_dir, repo_root) == "":
        print(f"validation_status: REFUSED task-dir-outside-root {task_dir}{_main_checkout_hint(repo_root)}",
              file=sys.stderr)
        return repo_root, 6
    if not _pr_bind(task_dir, repo_root, force=True):
        print("validation_status: REFUSED head-mismatch review worktree is not usable", file=sys.stderr)
        return repo_root, 6
    return wt, None


def _main_checkout_hint(repo_root: Path) -> str:
    """` (run from the main checkout <dir>)` when `repo_root` is a linked git worktree, else ""."""
    rc1, common, _ = _run_git_command(["rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=repo_root)
    rc2, gdir, _ = _run_git_command(["rev-parse", "--path-format=absolute", "--git-dir"], cwd=repo_root)
    if rc1 != 0 or rc2 != 0 or not common.strip() or not gdir.strip():
        return ""
    if _same_dir(common.strip(), gdir.strip()):
        return ""
    return f" (run from the main checkout {Path(common.strip()).parent})"


def _cmd_run(args: argparse.Namespace) -> int:
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return 1
    measure_root, _pr_rc = _pr_enter(task_dir, repo_root, confirm=True)  # == repo_root unless a pr-review task
    if _pr_rc is not None:
        return _pr_rc

    if not pr_run_env.is_pr_review(task_dir):
        # A recording run from another branch than the one the base was recorded on syncs the wrong tree:
        # refuse unless $LAIATH_VALIDATION_BASE overrides the recorded base (`run` has no --base flag).
        r = task_base.resolve_base(repo_root, task_dir, getattr(args, "base", None))
        if r.source == "stop" and r.note.startswith("BASE-STOP branch-changed"):
            print(f"validation_status: REFUSED {r.note}", file=sys.stderr)
            return 6
    if _require_testset_file(task_dir) is None:
        return 1
    testset = _load_testset(task_dir)

    if not isinstance(testset, dict):
        # Testset-level G4 (root is not a mapping: a YAML list/scalar/empty
        # file) — refuse the same way as any other testset-level lint error,
        # before ever touching `testset.get(...)` below.
        lint_errors, _lint_warnings = lint_testset(testset)
        config_lint = [f"{rid} {msg}" for rid, cid, msg in lint_errors if rid == "G4" and cid == ""]
        if config_lint and not args.force:
            print(
                f"validation_status: config-lint: {'; '.join(config_lint)} "
                f"(--force overrides)",
                file=sys.stderr,
            )
            return 6
        testset = {}  # --force: normalize so `.get()` below doesn't crash; no cases exist to run

    case = None
    for c in testset.get("cases") or []:
        if c.get("id") == args.case_id:
            case = c
            break
    if case is None:
        print(f"validation_status: case {args.case_id} not found in {task_dir / TESTSET_FILE}", file=sys.stderr)
        return 1

    if _case_tier(case) == "prep" and (pp := _prep_pass(task_dir, case)):
        # C-ONESHOT: a prep case with a PASS record runs nothing and writes no record; --force does not override.
        print(f"PREP-DONE {args.case_id} commit={str(pp.get('commit', ''))[:7]} at={pp.get('timestamp')}")
        return 0

    if not getattr(args, "sweep", False):
        # HG-019: a single-case run honours the case's `boxes:` pin like the sweep's box filter does.
        pol = _box_policy(case, (case.get("provenance") or {}).get("pid", ""))
        here = {"box": _box_identity("gpu", os.environ.get("LAIATH_GPU_EXEC"), None, "", task_dir)}
        if not _box_allowed(here, pol, task_dir):
            print(f"validation_status: REFUSED box-not-allowed: case {args.case_id} boxes={','.join(pol)} "
                  f"current box={here['box'].get('name') or here['box'].get('exec') or '-'}", file=sys.stderr)
            return 6

    cmd = (case.get("run") or {}).get("cmd")
    if not cmd:
        print(
            f"validation_status: case {args.case_id} has no run.cmd; "
            "dispatch via skill then append",
            file=sys.stderr,
        )
        return 2

    at_base = bool(getattr(args, "at_base", False))
    args.at_base_sha = None
    args.forced_probe = None
    args.shared_output = None
    if at_base:
        if case.get("new"):
            print(f"validation_status: --at-base is only for new: false cases; {args.case_id} is new: true (no override)", file=sys.stderr)
            return 6
        experiment = getattr(args, "experiment", None)
        if (_perf_session_task(task_dir) or _path_session_perf_case(task_dir, case)) \
                and not _experiment_allows_base(task_dir, args.case_id, experiment):
            print(_PERF_SESSION_BASE_REFUSAL, file=sys.stderr)
            return 6
        args.at_base_experiment = experiment or None
        base, base_stop = _case_base(task_dir, case, argparse.Namespace(base=None), measure_root)
        if base_stop:
            print(f"validation_status: --at-base: {base_stop}", file=sys.stderr)
            return 6
        if not base:
            print(f"validation_status: --at-base: cannot resolve base ({_BASE_TEXT})", file=sys.stderr)
            return 6
        if not os.environ.get("LAIATH_GPU_SYNC"):
            print("validation_status: --at-base needs LAIATH_GPU_SYNC to sync the base commit", file=sys.stderr)
            return 6
        # A short / symbolic base (e.g. LAIATH_VALIDATION_BASE=b72fbfa42) must be the full sha:
        # the SYNC hook reports `SYNCED <full sha>` and the sync check compares them verbatim.
        rc_b, out_b, _ = _run_git_command(["rev-parse", "--verify", f"{base}^{{commit}}"], cwd=measure_root)
        if rc_b != 0 or not out_b.strip():
            print(f"validation_status: --at-base: base {base!r} is not a commit here", file=sys.stderr)
            return 6
        args.at_base_sha = out_b.strip()

    if not args.force:
        lint_errors, _lint_warnings = lint_testset(testset, task_dir=task_dir)
        config_lint = [
            f"{rid} {msg}" for rid, cid, msg in lint_errors
            if (rid == "G4" and cid == "")
            or (cid == args.case_id and (rid == "G1" or rid == "G4" or rid.startswith("S")))
            or (cid == args.case_id and rid in ("driver-without-replay-case", "driver-without-selftest"))
        ]
        if config_lint:
            print(
                f"validation_status: config-lint: {'; '.join(config_lint)} "
                f"(--force overrides)",
                file=sys.stderr,
            )
            return 6

    # Stamp first: its `tree` decides whether this case's code is committed
    # (committed view, runs file) or not (working-tree view, pending file).
    stamp = _ensure_stamp(task_dir, measure_root, testset)
    if not at_base and not stamp.get("tree"):
        print("validation_status: could not snapshot the working tree; nothing recorded", file=sys.stderr)
        return 1
    stamp["case_fingerprint"] = _case_fingerprint(measure_root, case, testset)
    reasons = [] if at_base else _pending_reasons(
        measure_root, task_dir, case, testset, stamp.get("tree", ""), _read_runs(task_dir)
    )
    # drives the GPU snapshot sync; driver/def edits sync HEAD. A bound pr-review task syncs a snapshot only for a
    # dirty measured path: a task-dir dep edit is `code` for the record but the PR head is what the box must run.
    scope_dirty = (
        _scope_dirty(measure_root, case, testset, stamp.get("tree", ""), measured_only=True)
        if not at_base and _pr_split(measure_root) is not None else "code" in reasons
    )
    stamp["scope_dirty"] = scope_dirty
    stamp["pending_reason"] = reasons
    # Any run (driver/def-only pending, or committed with no reason) still syncs a snapshot when code outside the case
    # scope differs from HEAD: the sync hook ships the working tree and refuses a HEAD sync of a dirty tree
    # (`tree-dirty`). The case key equals HEAD's, so a committed record stays committed and carries `sync_commit`.
    snapshot_sync = scope_dirty or (
        not at_base and _pr_split(measure_root) is None and _worktree_dirty_outside_tasks(measure_root)
    )
    _view: dict = {}

    def gate_status() -> dict:
        if not _view:
            _view.update(
                _verify_status(task_dir, repo_root, testset, stamp["tree"])
                if stamp.get("tree") and (reasons or (_load_current_status(task_dir).get("summary") or {}).get("key_edits"))
                else _load_current_status(task_dir)
            )
        return _view

    # Sweeps (cmd_run_many) keep the `after:` gate; a single named `run <task> <id>` passes
    # it in fix context (not a --force run). Neither passes the tier0-red gate.
    single = not getattr(args, "sweep", False)
    ran_past: list[str] = []
    _fix_hint = (
        "a single named run passes it only in fix context "
        "(uncommitted fix or unpromoted testset/driver edit)"
    )
    _fix_ctx: list[bool] = []

    def in_fix_context() -> bool:
        if not _fix_ctx:
            _fix_ctx.append(bool(reasons) or _tracked_edit_outside_tasks(measure_root))
        return _fix_ctx[0]

    # plan.md §K12: a case of an unimplemented WP is not run at HEAD and does not count tier0-red.
    wp_pending = {} if at_base else _wp_pending(task_dir, testset.get("cases") or [])
    if not args.force and args.case_id in wp_pending:
        print(f"validation_status: unstarted-wp: {args.case_id} {','.join(wp_pending[args.case_id])} — its WP is not "
              f"implemented yet; it runs after the implement item completes (--force overrides)", file=sys.stderr)
        return 6

    # A tier1/tier2 case never runs before tier0 is green (a prep case is before tier0): no --force, single-run or fix-context override.
    if _case_tier(case) not in ("prep", "tier0") and not at_base and (red := _smoke_red(gate_status())):
        # plan.md §6.3 C-RED (D14): UNSTARTED-WP tier0 cases count red; name the unfinished WPs
        red = [f"{r.split(':', 1)[0]}(UNSTARTED-WP {' '.join(w.split(':', 1)[0] for w in wp_pending[r.split(':', 1)[0]])})"
               if r.split(":", 1)[0] in wp_pending else r for r in red]
        print(f"validation_status: tier0-red: {' '.join(red)} — refusing {_case_tier(case)} case {args.case_id}; tier0 must be green first (no override)", file=sys.stderr)
        return 4

    if not args.force and not at_base and case.get("after"):
        blocked = _blocked_by(gate_status(), case)
        if blocked:
            if not single or not in_fix_context():
                print(
                    f"validation_status: blocked: {args.case_id} after {' '.join(blocked)} "
                    f"(--force overrides)" + (f"; {_fix_hint}" if single else ""),
                    file=sys.stderr,
                )
                return 5
            ran_past += blocked
    # Case key `ra: [RA-<n>]` (plan.md §6.3, D23): an environment RA a case lists is re-read first (read form only, RT-S05);
    # a listed RA that is not ok refuses the case with exit 5 (ENV-MISSING), in a sweep and a single run alike (no fix-context pass).
    # An environment RA is a box fact, so it gates a `--at-base` run exactly as a HEAD run (D5: holds for the whole run).
    ra_ids = _case_ra_ids(case)
    if ra_ids and not args.force:
        reread: set[str] = set()
        ra_red = _ra_recheck_env(task_dir, repo_root, ra_ids, reread=reread)
        ra_red += [u for u in _ra_unmet(task_dir, ra_ids, box=_my_box())
                   if u.split(":")[0] not in reread
                   and not any(x.startswith(u.split(":")[0] + ":") for x in ra_red)]
        if ra_red:
            args._ra_blocked = True
            print(
                f"validation_status: blocked: {args.case_id} ra {' '.join(ra_red)} (ENV-MISSING; --force overrides)",
                file=sys.stderr,
            )
            return 5
    if args.force:
        _forced_why = []
        if not at_base and case.get("after") and _blocked_by(gate_status(), case):
            _forced_why.append("after")
        if ra_ids and _ra_unmet(task_dir, ra_ids, box=_my_box()):
            _forced_why.append("ra")
        if _forced_why:
            args.forced_probe = {**(args.forced_probe or {}), "forced": True, "forced_reason": "+".join(_forced_why)}
    if ran_past:
        print(
            f"validation_status: note: {args.case_id} ran ahead of {' '.join(ran_past)}; "
            f"the regression sweep re-runs them",
            file=sys.stderr,
        )

    if not at_base and _entries_by_id(gate_status()).get(args.case_id, {}).get("fail_confirmed"):
        if not args.force:
            if _run_once_case(case):
                print(
                    f"validation_status: heavy case runs once (cost: heavy or est_min >= {HEAVY_EST_MIN}): FAIL is final on this code; "
                    f"prove the fix on a light repro (debug.md Heavy FAIL), then run it once after the code changes -- "
                    f"no hand re-run ({args.case_id}; --force overrides, recorded)",
                    file=sys.stderr,
                )
                return 6
            print(
                f"validation_status: FAIL confirmed on this code (an earlier PASS or FAIL on this key; a first FAIL gets one hand re-run); change the code -- "
                f"no tie-break run ({args.case_id}; --force overrides, recorded)",
                file=sys.stderr,
            )
            return 6
        args.forced_probe = {**(args.forced_probe or {}), "forced": True, "forced_reason": "fail-confirmed"}

    bucket, _slug = _classify_pid((case.get("provenance") or {}).get("pid", ""))
    machine = _resolve_machine(case, bucket)
    record_machine = os.environ.get("LAIATH_GPU_MACHINE", machine) if machine == "gpu" else machine

    if at_base and machine != "gpu":
        print(f"validation_status: --at-base needs a machine: gpu case; {args.case_id} is {machine}", file=sys.stderr)
        return 6

    if machine == "gpu" and _infra_refuse_if_abort(task_dir):
        return 8

    # K7: a killed tree that survived (or a target-down kill) is reaped before anything new runs on this target.
    clean_ok, survivors = _reap_pending(task_dir, repo_root, "gpu" if machine == "gpu" else "local",
                                        os.environ.get("LAIATH_GPU_EXEC"))
    if not clean_ok:
        print(f"[validation_status] CLEANUP-PENDING target={'gpu' if machine == 'gpu' else 'local'} "
              f"status=survivors pids={','.join(str(p) for p in survivors) or '-'}", flush=True)
        return _finalize_run(
            args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0, "",
            machine=record_machine, inconclusive_reason="cleanup-survivors",
        )

    # R2b: a new: true GPU case needs a clean box probe at the current key (probe: skip exempts).
    if machine == "gpu" and case.get("new") is True and not at_base and case.get("probe") != "skip":
        pkey = _probe_key(task_dir, measure_root)
        failed = _probe_state(task_dir, pkey)
        if failed and not args.force:
            print(
                f"validation_status: probe: {', '.join(failed)} — refusing new GPU case {args.case_id}; "
                f"run `validation_status.py probe {_rel_task_dir(task_dir, repo_root) or task_dir}` first "
                f"(--force overrides, recorded)",
                file=sys.stderr,
            )
            return 6
        if failed:
            args.forced_probe = {**(args.forced_probe or {}), "forced": True, "probe_key": pkey, "probe_failed": failed}

    # D3 (strict, locked): never execute a machine:gpu cargo-test case that
    # has no positive evidence_required pattern — a vacuous/skipped test
    # must not be able to produce a false PASS.
    if machine == "gpu" and "cargo test" in cmd and not _has_positive_gpu_evidence(case):
        return _finalize_run(
            args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0, "",
            machine=record_machine, inconclusive_reason="no-positive-evidence",
        )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # one stamp: log path, case tag, capture dir
    rerun = getattr(args, "_cotenant_rerun", False)
    case_part = f"{args.case_id}-rerun" if rerun else args.case_id
    case_tag = f"{case_part}-{ts}-{secrets.token_hex(2)}"
    device = None
    remote_commit = None
    ship_before = None  # the ship id read by the before-check (RT-10)
    stamp_checked = None  # the hook's STAMP path once the before-check passed (R4/R5)
    stamp_skipped = False
    sync_commit = None
    detach_tree = None  # the hook's EXEC dir (WP2c job cwd)
    gpu_inner = None  # the exec wrapper's command text, without the wrapper
    exec_wrapper = None  # read by _remote_rc_outcome on every FAIL, local runs included
    if machine == "gpu":
        exec_wrapper = os.environ.get("LAIATH_GPU_EXEC")
        if not exec_wrapper:
            return _finalize_run(
                args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0, "",
                machine=record_machine, inconclusive_reason="no-gpu-exec",
            )

        probe_cmd = _selector_export() + os.environ.get("LAIATH_GPU_PROBE", "sycl-ls")
        expect_re = os.environ.get("LAIATH_GPU_EXPECT", "level_zero:gpu")
        sync_cmd = os.environ.get("LAIATH_GPU_SYNC")
        commit = stamp.get("commit", "")

        def _target_down(artifact_rel: str, remote: str | None) -> int:
            return _finalize_run(
                args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0,
                str(task_dir / artifact_rel) if artifact_rel else "",
                machine=record_machine, device=device, remote_commit=remote, inconclusive_reason="target-down",
            )

        def _probe_device() -> tuple[str | None, str]:
            rc_probe, probe_out = _run_gpu_exec(exec_wrapper, probe_cmd, repo_root)
            if rc_probe == 0:
                for line in probe_out.splitlines():
                    if re.search(expect_re, line):
                        return line.strip(), probe_out
            return None, probe_out

        _sel = (os.environ.get(gpu_target.SELECTOR) or "").strip()
        box_exec_key = gpu_target.box_key(exec_wrapper, _sel)
        _cached = _probe_cache_get(stamp, record_machine, commit, box_exec_key)
        device = _cached[0] if _cached else None
        args._box_host = _cached[1] if _cached else ""
        args._box_bdf = _cached[2] if _cached else None
        if device is None:
            device, probe_out = _probe_device()
            if device is None:
                held = [None]

                def _retry_probe() -> tuple[bool, str]:
                    held[0], o = _probe_device()
                    return held[0] is not None, o

                verdict, _o, ilog = _infra_gate(task_dir, repo_root, probe_out, retry=_retry_probe)
                if verdict == "recovered":
                    device = held[0]
                elif verdict == "abort":
                    _target_down(ilog, None)
                    _infra_say(_infra_abort_line(task_dir))
                    return 8
                else:
                    return _finalize_run(
                        args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0, "",
                        machine=record_machine, inconclusive_reason="no-gpu",
                    )
            args._box_host, args._box_bdf = _probe_host_card(exec_wrapper, repo_root, _sel)
            if commit:  # unresolvable HEAD: don't persist a cache keyed on ""
                _probe_cache_set(task_dir, stamp, record_machine, commit, box_exec_key, device, args._box_host,
                                 args._box_bdf)

        remote_commit = commit
        exec_cmd = cmd
        raw_case_cmd = cmd  # the case's own command, before a hook `EXEC cd '<dir>' && ...` override
        if sync_cmd:
            # Dirty case scope: sync a deterministic snapshot commit of the
            # working tree; clean scope: HEAD.
            sync_commit = args.at_base_sha or commit
            if snapshot_sync:
                # The hook compares the whole working tree with the commit (`tree-dirty`), so ship the whole tree:
                # stamp["tree"] holds only the case specs, and an unstaged edit outside them keeps its HEAD blob there.
                # A bound pr-review task keeps the measured-half tree.
                sync_commit = _snapshot_commit(
                    measure_root,
                    stamp["tree"] if _pr_split(measure_root) is not None else _snapshot_one(measure_root, ["."]),
                )
                if not sync_commit:
                    # Syncing HEAD instead would record a HEAD result as the
                    # working tree's: fail closed.
                    return _finalize_run(
                        args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0,
                        _save_sync_log(task_dir, args.case_id, 1,
                                       "validation_status: git commit-tree failed for the snapshot tree"),
                        machine=record_machine, device=device, remote_commit="",
                        inconclusive_reason="remote-stale",
                    )
                stamp["sync_commit"] = sync_commit

            ship_rel, ship_refusal = _ship_task_check(task_dir, repo_root)
            if ship_refusal:
                return _finalize_run(
                    args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0,
                    _save_sync_log(task_dir, args.case_id, 1, ship_refusal),
                    machine=record_machine, device=device, remote_commit="",
                    inconclusive_reason="remote-stale",
                )

            def _do_sync() -> tuple[int, str, str | None, str | None]:
                rc_sync, sync_out = _run_shell(
                    sync_cmd, repo_root,
                    extra_env={
                        "LAIATH_CASE_CMD": cmd,
                        "LAIATH_TASK_DIR": ship_rel,
                        "LAIATH_SYNC_COMMIT": sync_commit,
                        **({"LAIATH_SYNC_TREE": "base"} if args.at_base_sha else {}),
                    },
                )
                synced = None
                for line in sync_out.splitlines():
                    line = line.strip()
                    if line.startswith("SYNCED "):
                        synced = line[len("SYNCED "):].strip()
                return rc_sync, sync_out, synced, _sync_exec_override(sync_out, cmd)

            def _sync_ok(r: tuple) -> bool:
                return r[0] == 0 and bool(r[2]) and r[2] == sync_commit

            sync_res = _do_sync()
            if not _sync_ok(sync_res):
                held_sync = [sync_res]

                def _retry_sync() -> tuple[bool, str]:
                    held_sync[0] = _do_sync()
                    return _sync_ok(held_sync[0]), held_sync[0][1]

                verdict, _o, ilog = _infra_gate(task_dir, repo_root, sync_res[1], retry=_retry_sync)
                sync_res = held_sync[0]
                if verdict == "abort":
                    _target_down(ilog, sync_res[2] or "")
                    _infra_say(_infra_abort_line(task_dir))
                    return 8
            rc_sync, sync_out, synced_sha, override_exec = sync_res
            if rc_sync != 0 or not synced_sha or synced_sha != sync_commit:
                # Record what the remote actually reported (not HEAD): "" when
                # SYNC printed no SYNCED line at all.
                return _finalize_run(
                    args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0,
                    _save_sync_log(task_dir, args.case_id, rc_sync, sync_out),
                    machine=record_machine, device=device, remote_commit=synced_sha or "",
                    inconclusive_reason="remote-stale",
                )
            _infra_clear(task_dir)
            remote_commit = synced_sha
            if override_exec:
                exec_cmd = override_exec
            if exec_wrapper != "local":
                stamp_path = remote_guard.parse_sync(sync_out)["stamp"]
                if stamp_path:
                    v_before, got_before, ship_before = remote_guard.check_stamp_ship(
                        lambda c: _run_gpu_exec(exec_wrapper, c, repo_root), stamp_path, sync_commit)
                    if v_before == "ok":
                        stamp_checked = stamp_path
                        detach_tree = remote_guard.exec_tree(override_exec)
                    elif v_before == "unreachable":
                        verdict, _o, ilog = _infra_gate(task_dir, repo_root, "ssh: unreachable (STAMP-CHECK before)")
                        if verdict == "abort":
                            _target_down(ilog, synced_sha)
                            _infra_say(_infra_abort_line(task_dir))
                            return 8
                        return _finalize_run(
                            args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0,
                            _save_sync_log(task_dir, args.case_id, rc_sync,
                                           sync_out + f"\nSTAMP-CHECK before unreachable want={sync_commit}\n"),
                            machine=record_machine, device=device, remote_commit=synced_sha,
                            inconclusive_reason="infra-interrupted",
                        )
                    else:
                        return _finalize_run(
                            args, task_dir, case, stamp, "INCONCLUSIVE", None, 0.0,
                            _save_sync_log(task_dir, args.case_id, rc_sync,
                                           sync_out + f"\nSTAMP-CHECK before {v_before} want={sync_commit} got={got_before}\n"),
                            machine=record_machine, device=device, remote_commit=synced_sha,
                            inconclusive_reason="remote-stale",
                        )
                else:
                    stamp_skipped = True
                    print("[validation_status] STAMP-CHECK skipped: hook printed no STAMP line", flush=True)
                    print("WARNING: STAMP-CHECK skipped: hook printed no STAMP line", file=sys.stderr)

        if PERF_RUNNER_TOKEN in exec_cmd:
            if args.at_base_sha:
                exec_cmd = _inline_perf_runner(exec_cmd, repo_root)
                role = (f"export LAIATH_VALIDATION_ROLE=base LAIATH_VALIDATION_BASE={shlex.quote(args.at_base_sha)}; ")
            else:
                # C-BASEVAL: the head run reads this case's at-base PERF_BASE values at the current base sha.
                head_base, _hb_stop = _case_base(task_dir, case, argparse.Namespace(base=None), measure_root)
                if head_base:
                    rc_hb, out_hb, _ = _run_git_command(["rev-parse", "--verify", f"{head_base}^{{commit}}"], cwd=measure_root)
                    head_base = out_hb.strip() if rc_hb == 0 else None
                role = "export LAIATH_VALIDATION_ROLE=head; " + _perf_base_env(task_dir, args.case_id, head_base,
                                                                               record_machine)
        else:
            role = (f"export LAIATH_VALIDATION_ROLE=base LAIATH_VALIDATION_BASE={shlex.quote(args.at_base_sha)}; "
                    if args.at_base_sha else "export LAIATH_VALIDATION_ROLE=head; ")
        # Export statements only before the case cmd (host-helper detection in VS and the CI exec wrapper): the tag
        # lets the capture's second exec call find the case process (RT-01); no pidfile echo.
        # The build-profile and backtrace names join the tag statement (D20; RT-01: still export-only).
        cmd = _gpu_wrapped_cmd(exec_wrapper, case_tag, role, exec_cmd)
        gpu_inner = _gpu_inner_cmd(exec_wrapper, case_tag, role, exec_cmd)

    runs_dir = task_dir / RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / f"{args.case_id}-{ts}{'-rerun' if rerun else ''}.log"
    # Capture (hang / device-lost / signal death) and the case tag. A local run captures its own process tree; a
    # remote exec wrapper runs the case elsewhere: its capture is a second exec call that finds the case by tag.
    case_cmd_text = (case.get("run") or {}).get("cmd") or ""
    cap, live, case_env = _make_watch(
        repo_root, task_dir, runs_dir, f"{case_part}-{ts}", args.case_id, case_tag, log_path, machine,
        exec_wrapper if machine == "gpu" else None, case_cmd_text)

    shared_paths: list[str] = []
    triggered_secs = 0.0
    memo = getattr(args, "share_memo", None)
    # K1: every run is bounded when it can be: the caller `--timeout`, else the est_min-derived cap, else none.
    import task_types
    _lite_min = (testset.get("time_cap") or {}).get("case_min") if task_types.lite_kind(testset.get("task_type")) else None
    cap_total, cap_basis = _default_cap_s(case, args.timeout, _lite_min)
    args._cap = {"s": None if cap_total is None else int(round(cap_total)), "basis": cap_basis}
    if live is not None:
        live.cap_s = args._cap["s"]
    if not getattr(args, "_cap_line_done", False):  # printed once per case run, not again on a cmd_run re-entry
        args._cap_line_done = True
        print(f"[validation_status] CAP case={args.case_id} cap_s=none reason={cap_basis}" if cap_total is None
              else f"[validation_status] CAP case={args.case_id} cap_s={args._cap['s']} basis={cap_basis}", flush=True)
    case_timeout = cap_total
    if memo is not None and machine != "gpu" and not at_base and stamp.get("tree"):
        cmd, shared_paths, producer_secs, triggered_secs = _share_rewrite(
            cmd, memo, stamp, args.case_id, runs_dir, repo_root, cap_total,
            task_dir=task_dir)
        args.shared_output = shared_paths or None
        if shared_paths and cap_total is not None:
            case_timeout = cap_total - producer_secs
    if machine != "gpu" or exec_wrapper == "local":  # a remote exec wrapper parses the prefix itself
        cmd = _host_helper_local(cmd)
    detach_id = None
    if machine == "gpu" and exec_wrapper and exec_wrapper != "local" and gpu_inner is not None:
        plan_d = _remote_detach_plan(exec_wrapper, sync_cmd, gpu_inner, case, role, exec_cmd, detach_tree,
                                     case_tag, args.case_id, case_timeout, bool(stamp_checked), raw_case_cmd)
        if plan_d:
            cmd, detach_id, _dl = plan_d

    marker_path = task_dir / _mk("running")
    try:
        marker_box = gpu_target.box_label(_box_identity(
            record_machine, os.environ.get("LAIATH_GPU_EXEC") if _gpu_record_machine(record_machine) else None, device,
            getattr(args, "_box_host", "") or "", task_dir, getattr(args, "_box_bdf", None)))
    except Exception:
        marker_box = None
    try:
        marker_tmp = marker_path.with_name(marker_path.name + f".{os.getpid()}.tmp")
        marker_tmp.write_text(json.dumps({
            "case": args.case_id,
            "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pid": os.getpid(),
            "cmd": cmd[:300],
            "tier": _case_tier(case),
            "at_base": bool(at_base),
            "box": marker_box,
        }), encoding="utf-8")
        os.replace(marker_tmp, marker_path)
    except OSError:
        pass
    def _marker_child(child_pid: int, child_start: str) -> None:
        """Case leader identity into the marker (WP1a2's JOB-LOST / stale clear kills the group by it)."""
        info = _marker_info(task_dir)
        if info is not None and info.get("pid") == os.getpid():
            info.update(child_pid=child_pid, child_start=child_start)
            _atomic_json(marker_path, info)

    # Local runs only (a remote wrapper builds elsewhere): note a target dir whose line-tables setting changed.
    bp_target = _build_profile_target(repo_root) if (machine != "gpu" or exec_wrapper == "local") else None
    bp_note = _build_profile_note(bp_target) if bp_target else None
    if bp_note:
        print(bp_note, flush=True)
    def _marker_done() -> None:
        try:
            marker_path.unlink()
        except OSError:
            pass
    watched = _spawn_and_watch(
        cmd, log_path, repo_root if machine == "gpu" else measure_root, cap=cap, live=live,
        case_timeout=case_timeout, cap_s=args._cap["s"],
        case_env=case_env, on_start=_marker_child, after_exec=_marker_done, log_note=bp_note)
    exit_code, timed_out, duration_s = watched["exit_code"], watched["timed_out"], watched["duration_s"]
    stuck_rec, cleanup_rec, tdown = watched["stuck_rec"], watched["cleanup_rec"], watched["tdown"]
    output, capture_recs = watched["output"], watched["capture_recs"]
    cap_state = watched["cap_state"]
    if (detach_id and exit_code == 124 and not timed_out
            and re.search(rf"^REMOTE-JOB deadline id={re.escape(detach_id)} ", output, re.M)):
        timed_out, cap_state = True, "remote-deadline"  # the job's own deadline stop: the clock alone never fails
    if bp_target:
        _build_profile_stamp(bp_target)  # after the run (RT-S6): an external build later is newer than this
    duration_s = round(duration_s + triggered_secs, 1)
    if (machine == "gpu" and exit_code == DRIVER_INCONCLUSIVE_EXIT and not timed_out
            and not getattr(args, "_cotenant_rerun", False) and _COTENANT_ABORT_RE.search(output)):
        # C4: the box guard saw a GPU cotenant. Ask $LAIATH_GPU_RECOVER once to reap what is provably ours:
        # `ENSURE ok reaped n=<k>` (k > 0) re-runs the case once (its record is the row result); anything else
        # is a foreign cotenant and records driver-inconclusive below, as before.
        rec_cmd = os.environ.get("LAIATH_GPU_RECOVER")
        reaped = 0
        if rec_cmd:
            rc_rec, rout = _run_recover(task_dir, repo_root, rec_cmd)
            _infra_update(task_dir, last_recover={**((_infra_read(task_dir) or {}).get("last_recover") or {}), "pid": None})
            m_reap = _REAPED_RE.search(rout.replace("\r", "")) if rc_rec == 0 else None
            reaped = int(m_reap.group(1)) if m_reap else 0
        if reaped > 0:
            print(f"COTENANT-REAPED case={args.case_id} n={reaped}", flush=True)
            args._cotenant_rerun = True  # at most one reap-retry per case run
            return cmd_run(args)
        print(f"COTENANT-FOREIGN case={args.case_id}", flush=True)
    if machine == "gpu" and exit_code == 0 and not timed_out:
        _infra_clear(task_dir)
    elif machine == "gpu" and (not timed_out or tdown) and os.environ.get("LAIATH_GPU_STATUS"):
        # A1: a failed case exec on a GPU case may be a lost target, not a test failure; K6: the liveness
        # sampler may have declared the target down (two non-ok kinds, or a reboot) and killed the case.
        tc = live.fin_tc if (tdown and live is not None and live.fin_tc is not None) else _target_check()
        rlog = _abort_if_rebooted(task_dir, tc)
        if not rlog and tdown and live is not None and live.rebooted and tc is not None:
            rlog = _infra_host_rebooted(task_dir, _parse_boot(tc[3])[0], tc[3], tc[1]) or "-"
        if tdown and live is not None and live.down_tc is not None and (tc is None or tc[0] == "ok"):
            tc = live.down_tc  # the box answered again meanwhile: record what the sampler saw
        if rlog:  # a foreign reboot, whatever the TARGET kind: no RECOVER, no re-exec (D-DET point 4)
            _finalize_run(
                args, task_dir, case, stamp, "INCONCLUSIVE", exit_code, duration_s,
                str(task_dir / rlog), machine=record_machine, device=device,
                remote_commit=remote_commit, inconclusive_reason="target-down", capture=capture_recs,
                moment=_moment_emit(watched["moment"], log_path, True), timeout_signal=watched["timeout_signal"],
            )
            _infra_say(_infra_abort_line(task_dir))
            return 8
        if tc is not None and tc[0] != "ok":
            prior = (_infra_read(task_dir) or {}).get("state")
            ilog = _infra_observe(task_dir, output, tc)
            rc_rec = _finalize_run(
                args, task_dir, case, stamp, "INCONCLUSIVE", exit_code, duration_s,
                str(task_dir / ilog), machine=record_machine, device=device,
                remote_commit=remote_commit, inconclusive_reason="target-down", capture=capture_recs,
                moment=_moment_emit(watched["moment"], log_path, True), timeout_signal=watched["timeout_signal"],
            )
            if getattr(args, "_rerun_after_recover", False):
                return rc_rec
            verdict, _o = _infra_recover(task_dir, repo_root, ilog, prior_state=prior)
            if verdict == "abort":
                _infra_say(_infra_abort_line(task_dir))
                return 8
            args._rerun_after_recover = True  # re-sync + exec once; its record is the row result
            return cmd_run(args)
    perf = _parse_perf_ratio(output)
    phases = _parse_phases(output)
    # The clock alone never fails a case: only a stuck verdict (positive evidence) does; a cap without one is
    # INCONCLUSIVE.
    inconclusive_reason = None
    if stuck_rec is not None:
        outcome = "FAIL"
    elif timed_out:
        outcome = "INCONCLUSIVE"
        inconclusive_reason = "target-down" if tdown else f"timeout-no-stuck-evidence:{cap_state}"
    else:
        outcome = "PASS" if exit_code == 0 else "FAIL"

    if outcome == "FAIL" and not timed_out and _INFRA_RE.search(output) and not _REAL_FAIL_RE.search(output):
        outcome = "INCONCLUSIVE"
        inconclusive_reason = "machine-error:network"

    after_rc = None
    if machine == "gpu" and exec_wrapper != "local" and not timed_out:
        if stamp_checked and outcome in ("PASS", "FAIL"):
            v_after, got_after, ship_after = remote_guard.check_stamp_ship(
                lambda c: _run_gpu_exec(exec_wrapper, c, repo_root), stamp_checked, sync_commit,
                want_ship=ship_before, compare_ship=True)
            if v_after == "unreachable":
                after_rc = 255
                outcome, inconclusive_reason = "INCONCLUSIVE", "infra-interrupted"
            elif v_after != "ok":
                outcome, inconclusive_reason = "INCONCLUSIVE", "stamp-changed"
            try:
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(f"\nSTAMP-CHECK after {v_after} want={sync_commit} got={got_after} "
                             f"ship_want={ship_before or '-'} ship_got={ship_after or '-'}\n")
            except OSError:
                pass
        elif outcome == "FAIL" and exit_code == 255:
            after_rc, _true_out = _run_gpu_exec(exec_wrapper, "true", repo_root)
    if outcome == "FAIL":
        outcome, rc_reason = _remote_rc_outcome(
            machine, exec_wrapper, exit_code, timed_out, outcome, output[-4000:], after_rc)
        if rc_reason:
            inconclusive_reason = rc_reason

    if outcome == "FAIL" and not timed_out:
        infra = _infra_reason(output)
        if infra:
            outcome = "INCONCLUSIVE"
            inconclusive_reason = infra

    if outcome == "FAIL" and not timed_out:
        nr = _never_ran_reason(output, exit_code)
        if nr:
            outcome = "INCONCLUSIVE"
            inconclusive_reason = nr

    if outcome == "FAIL" and not timed_out and exit_code == DRIVER_INCONCLUSIVE_EXIT:
        outcome = "INCONCLUSIVE"
        inconclusive_reason = "driver-inconclusive"
        if _perf_wall(output).get("state") == "ungraded":
            inconclusive_reason = "perf-wall"   # STAB-3c: the wall excluded every request of the point

    skip_reason = _self_skip_reason(output, _gate_skip(case)) if outcome == "PASS" else None
    if skip_reason:
        outcome = "INCONCLUSIVE"
        inconclusive_reason = (
            "gpu-skipped" if machine == "gpu" and _GPU_SKIP_LINE_RE.search(output) else "env-skipped")
        try:
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"\nSKIP-REASON {skip_reason}\n")
        except OSError:
            pass

    evidence: dict[str, str] = {}
    metric_failures: list[str] = []
    if outcome == "PASS":
        evidence_required = case.get("evidence_required") or []
        res = _match_evidence(case, output)
        evidence = {m["pattern"]: m["text"] for m in res["matched"]}
        metric_failures = res["metric_failures"]
        if at_base:
            # Base runs are judged on exit code / classifiers / argv echo only;
            # evidence_required and expect describe the HEAD run (recorded, not judged).
            if evidence_required and res["missing"]:
                print(
                    f"validation_status: at-base: evidence_required not judged "
                    f"({len(res['missing'])}/{len(evidence_required)} patterns absent)",
                    file=sys.stderr,
                )
        else:
            if evidence_required and res["missing"]:
                outcome = "INCONCLUSIVE"
                if inconclusive_reason is None:
                    names = {n for ev in evidence_required for n in evidence_test_names(ev.get("pattern", ""))}
                    if names and not any(re.search(rf"\b{re.escape(n)}\b", output) for n in names):
                        inconclusive_reason = "evidence-tests-absent (cfg-gated? check --features)"
                if inconclusive_reason is None:
                    inconclusive_reason = "evidence-missing: " + "; ".join(p[:120] for p in res["missing"][:3])
                print(
                    f"validation_status: evidence-missing {args.case_id}: "
                    f"{len(res['missing'])}/{len(evidence_required)} patterns absent",
                    file=sys.stderr,
                )
            if metric_failures:
                outcome = "FAIL"

    if outcome == "PASS" and isinstance(case.get("server"), dict) and case["server"].get("argv"):
        declared_argv = case["server"]["argv"]
        # A base run starts without the flags the case marks head-only (they do not exist at base, HG-009).
        drop_flags = (case["server"].get("head_only_flags") or []) if at_base else []
        if not isinstance(drop_flags, list):
            drop_flags = []
        argv_lines = [m.group(1) for m in _SERVER_ARGV_RE.finditer(output)]
        if not argv_lines:
            outcome = "INCONCLUSIVE"
            inconclusive_reason = "no-argv-echo"
            print(
                f"validation_status: no-argv-echo {args.case_id}: no SERVER_ARGV line found in output",
                file=sys.stderr,
            )
        else:
            # A driver may start several servers (HG-006): any matching SERVER_ARGV line passes the declaration;
            # on none matching, the first line's mismatch is reported.
            mismatch_detail = None
            for _i, _argv_line in enumerate(argv_lines):
                _md = _server_argv_mismatch(_argv_line, declared_argv, drop_flags)
                if _md is None:
                    mismatch_detail = None
                    break
                if _i == 0:
                    mismatch_detail = _md
            if mismatch_detail:
                outcome = "INCONCLUSIVE"
                inconclusive_reason = "argv-mismatch"
                print(
                    f"validation_status: argv-mismatch {args.case_id}: {mismatch_detail}",
                    file=sys.stderr,
                )

    if stamp_skipped:
        evidence = {**evidence, "stamp_check": "skipped"}
    return _finalize_run(
        args, task_dir, case, stamp, outcome, exit_code, duration_s, str(log_path),
        machine=record_machine, device=device, remote_commit=remote_commit,
        inconclusive_reason=inconclusive_reason, evidence=evidence or None, perf=perf,
        phases=phases or None, metric_failures=metric_failures or None, capture=capture_recs,
        stuck=stuck_rec, cleanup=cleanup_rec,
        moment=_moment_emit(watched["moment"], log_path, outcome != "PASS"), timeout_signal=watched["timeout_signal"],
        skip_reason=skip_reason,
    )


def _match_evidence(case: dict, text: str) -> dict:
    """Match a case's evidence_required against `text`: matched/missing/metrics/metric_failures."""
    matched: list[dict] = []
    missing: list[str] = []
    metrics: list[str] = []
    metric_failures: list[str] = []
    for ev in case.get("evidence_required") or []:
        pattern = ev.get("pattern", "")
        try:
            m = re.search(pattern, text, re.MULTILINE)
        except re.error as e:
            print(f"validation_status: bad evidence_required pattern {pattern!r}: {e}", file=sys.stderr)
            m = None
        if not m:
            missing.append(pattern)
            continue
        matched.append({"pattern": pattern, "text": m.group(0)})
        expect = ev.get("expect")
        if not expect:
            continue
        try:
            v = float(m.group("v"))
        except (IndexError, ValueError, TypeError):
            v = None
        metrics.append(f"{pattern}: v={v}")
        value = expect.get("value") if isinstance(expect, dict) else None
        tol_pct = (expect.get("tol_pct") if isinstance(expect, dict) else None) or 0
        if not isinstance(value, (int, float)) or not isinstance(tol_pct, (int, float)):
            # Malformed `expect` must not crash AFTER the case ran
            # (the run record would be lost); fail the metric instead.
            metric_failures.append(f"{pattern}: invalid expect {expect!r} (need numeric value/tol_pct)")
        elif v is None:
            metric_failures.append(f"{pattern}: unparseable v expected {_fmt_num(value)}±{_fmt_num(tol_pct)}%")
        elif abs(v - value) > (tol_pct / 100.0) * abs(value):
            metric_failures.append(f"{pattern}: got {_fmt_num(v)} expected {_fmt_num(value)}±{_fmt_num(tol_pct)}%")
    return {"matched": matched, "missing": missing, "metrics": metrics, "metric_failures": metric_failures}


def cmd_replay(args: argparse.Namespace) -> int:
    """Match a case's evidence_required against a recorded output file; never writes records."""
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir() or _require_testset_file(task_dir) is None:
        print(f"validation_status: task dir/testset not found: {task_dir}", file=sys.stderr)
        return 1
    testset = _load_testset(task_dir)
    case = next((c for c in (testset.get("cases") or []) if isinstance(testset, dict) and c.get("id") == args.case_id), None)
    if case is None:
        print(f"validation_status: case {args.case_id} not found", file=sys.stderr)
        return 1
    try:
        text = Path(args.output).read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
    except OSError as exc:
        print(f"validation_status: cannot read --output: {exc}", file=sys.stderr)
        return 1
    res = _match_evidence(case, text)
    total = len(res["matched"]) + len(res["missing"])
    print(f"REPLAY {args.case_id} matched={len(res['matched'])}/{total} missing={json.dumps(res['missing'], ensure_ascii=False)}")
    for line in res["metrics"]:
        print(f"REPLAY-METRIC {line}")
    for line in res["metric_failures"]:
        print(f"REPLAY-METRIC-FAIL {line}")
    return 0 if not res["missing"] else 7


RT_DISPOSE_CAP = 5
# Every §5b category (plus `scope`) red-team must answer with a DEMAND or OK line (plan D4); `ASSUMPTION` lines count for `assumption`.
_RT_CATEGORIES = ("transition", "rollback", "accounting", "reentrancy", "back-compat", "default-config", "cross-scope", "tolerance",
                  "assumption", "config-matrix", "scope")
_RT_OK_RE = re.compile(r"^OK\s+(\S+)")
_RT_DEMAND_RE = re.compile(r"^DEMAND\s+(\S+)(?:\s+(BLOCK|HIGH|MED|LOW))?(?:\s+(RT-[\w-]+))?\s*\|\s*(.*)$")
# A `scope` disposition (plan item vs the input) names a WP/case or quotes the input line it rests on.
# Matched on the line with RT ids removed, so an RT-V1 id cannot satisfy the WP/case token.
_SCOPE_ROW_RE = re.compile(r'\b(?:WP[\w-]+|V\d\w*)\b|\bscope:(?:[DC]\d+|REF)\b|\S+:\d+`?\s+["“][^"”]{8,}')
# An `ASSUMPTION RT-<id> <claim> | evidence: ... | UNVERIFIED` line is a plan-owned row (never capped); id-less legacy -> RT-A<line>.
_RT_ASSUME_RE = re.compile(r"^ASSUMPTION\s+(?:(RT-[\w-]+)\s+)?(.*?)\s*\|\s*evidence:.*\|\s*UNVERIFIED\b")
# Its disposition: verified (file:line + description), a probe/extend case, or an accepted risk with a reason.
# Matched on the line with RT ids removed.
_ASSUME_ROW_RE = re.compile(
    r"\bverified:\s*`?[^\s`:]+:\d+`?\s+\S.{7,}|\b(?:probe\s*->|extend)\s+V\d\w*\b|\bra\s*->\s*RA-\d+\b|\baccepted risk:\s*\S.{14,}")
_REDTEAM_DISP_HEADING_RE = re.compile(r"^#{1,6}\s+.*Red-team disposition")
_DECISIONS_HEADING_RE = re.compile(r"^##[ \t]+(?:\d+(?:\.\d+)*\.?[ \t]+)?Decisions register\b", re.I)


def _strip_list_marker(line: str) -> str:
    """Drop leading whitespace and one list marker (`-`, `*`, `1.`) so an indented or bulleted line reads as a plain one."""
    return re.sub(r"^(?:[-*]|\d+\.)\s+", "", line.lstrip())


def _extract_plan_section(plan_path: Path, heading_re: re.Pattern[str], *, include_fenced: bool = True,
                          all_sections: bool = False) -> list[str]:
    """Return lines from the first outside-fence heading matching `heading_re` up to the next outside-fence heading of equal or fewer `#`.
    With `all_sections`, every matching section is collected and joined."""
    try:
        raw = plan_path.read_text(encoding="utf-8", errors="replace").replace("\r", "")
    except OSError:
        return []
    out: list[str] = []
    seen = False
    sec_level = 0
    fence_len = 0
    for line in raw.split("\n"):
        stripped = line.lstrip()
        if fence_len:
            if include_fenced and seen:
                out.append(line)
            if re.match(rf"^`{{{fence_len},}}[ \t]*$", stripped):
                fence_len = 0
            continue
        mf = re.match(r"^(`{3,})[^`]*$", stripped)
        if mf:
            fence_len = len(mf.group(1))
            if include_fenced and seen:
                out.append(line)
            continue
        hm = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            if not seen:
                if heading_re.match(stripped):
                    seen = True
                    sec_level = lvl
                    out.append(line)
                    continue
            elif lvl <= sec_level:
                if not all_sections:
                    break
                seen = False
                if heading_re.match(stripped):
                    seen = True
                    sec_level = lvl
                    out.append(line)
                continue
        if seen:
            out.append(line)
    return out


def _plan_missing_decision_ids(task_dir: Path, repo_root: Path) -> list[str]:
    """Check `§9 Decisions register` column-1 `d-` IDs against `.laiath/.option-pipeline/ledger.jsonl`."""
    sec_lines = _extract_plan_section(task_dir / "plan.md", _DECISIONS_HEADING_RE, include_fenced=False)
    if not sec_lines:
        return []
    dec_ids: list[str] = []
    seen_ids: set[str] = set()
    for line in sec_lines:
        s = line.strip()
        if not s.startswith("|"):
            continue
        parts = s.split("|")
        if len(parts) < 3:
            continue
        tok = parts[1].strip().strip("`").strip()
        if tok.startswith("d-") and len(tok) > 2 and not any(ch.isspace() for ch in tok) and tok not in seen_ids:
            seen_ids.add(tok)
            dec_ids.append(tok)
    if not dec_ids:
        return []
    ledger_p = repo_root / ".laiath" / ".option-pipeline" / "ledger.jsonl"
    known_ids: set[str] = set()
    if ledger_p.is_file():
        try:
            raw_lines = ledger_p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            raw_lines = []
        for raw_line in raw_lines:
            s = raw_line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            d = obj.get("decision") or obj
            if isinstance(d, dict):
                did = d.get("id")
                if isinstance(did, str) and did:
                    known_ids.add(did)
    return [did for did in dec_ids if did not in known_ids]


def _redteam_parse(task_dir: Path) -> list[dict]:
    """DEMAND rows of <task>/testset-redteam*.md (C-RT2): id/sev/cat/sketch/bucket. `scope` rows are always dispose."""
    rows: list[dict] = []
    for f in sorted(task_dir.glob("testset-redteam*.md")):
        try:
            lines = f.read_bytes().decode("utf-8", errors="replace").replace("\r", "").split("\n")
        except OSError:
            continue
        for n, line in enumerate(lines, 1):
            m = _RT_DEMAND_RE.match(line)
            am = None if m else _RT_ASSUME_RE.match(line)
            if am:
                rows.append({
                    "id": am.group(1) or f"RT-A{n}", "sev": "UNVERIFIED", "cat": "unverified",
                    "sketch": am.group(2).strip(), "bucket": "dispose", "unparsed": False, "file": f.name,
                })
                continue
            if not m:
                if re.match(r"^DEMAND\s", line):
                    head, _, tail = line.partition("|")
                    idm = re.search(r"RT-[\w-]+", head)
                    rows.append({
                        "id": idm.group(0) if idm else f"RT-L{n}", "sev": None, "cat": "-",
                        "sketch": line[len("DEMAND"):].strip().split(" | basis:", 1)[0].strip(),
                        "bucket": "dispose", "unparsed": True, "file": f.name,
                    })
                continue
            cat, sev, rid, rest = m.group(1), m.group(2), m.group(3), m.group(4)
            sketch = rest.split(" | basis:", 1)[0].strip()
            rows.append({
                "id": rid or f"RT-L{n}", "sev": sev, "cat": cat, "sketch": sketch,
                "bucket": "dispose" if cat == "scope" or sev not in ("MED", "LOW") else "checklist", "unparsed": False,
                "file": f.name,
            })
    return rows


def _redteam_coverage(task_dir: Path) -> tuple[bool, bool, set[str], list[str]]:
    """(any redteam file, REDTEAM-FAILED first line, categories answered, `DEMAND scope` / `OK scope` lines)."""
    seen_file = failed = False
    cats: set[str] = set()
    scope_lines: list[str] = []
    for f in sorted(task_dir.glob("testset-redteam*.md")):
        try:
            lines = f.read_bytes().decode("utf-8", errors="replace").replace("\r", "").split("\n")
        except OSError:
            continue
        seen_file = True
        if lines and lines[0].strip().startswith("REDTEAM-FAILED"):
            failed = True
        for line in lines:
            m = _RT_DEMAND_RE.match(line)
            if m:
                cats.add(m.group(1))
                if m.group(1) == "scope":
                    scope_lines.append(line)
                continue
            dm = re.match(r"^DEMAND\s+(\S+)", line)
            if dm:
                cats.add(dm.group(1))
                if dm.group(1) == "scope":
                    scope_lines.append(line)
                continue
            om = _RT_OK_RE.match(line)
            if om:
                cats.add(om.group(1))
                if om.group(1) == "scope":
                    scope_lines.append(line)  # RT-41: an `OK scope | scope:<id> <reason>` line answers the id, opens no RT row
            elif line.startswith("ASSUMPTION"):
                cats.add("assumption")
    return seen_file, failed, cats, scope_lines


def _redteam_incomplete(task_dir: Path) -> list[str]:
    """Ids `cat:<c>` / `scope:D<n>`/`scope:C<n>` red-team left unanswered (empty when no file or REDTEAM-FAILED)."""
    seen_file, failed, cats, scope_lines = _redteam_coverage(task_dir)
    if not seen_file or failed:
        return []
    out = [f"cat:{c}" for c in _RT_CATEGORIES if c not in cats]
    scope = load_scope(task_dir)  # no scope.json -> no scope ids (legacy tasks)
    if scope:
        concl = scope.get("conclusions")
        if concl:
            # v2 chapter: D ids + not_done components + the reference conclusion; ref_research is no longer a red-team id.
            nd = concl.get("not_done") if isinstance(concl, dict) else None
            ids = [d["id"] for d in deliverables(scope) if d.get("id")]
            ids += [x["component"] for x in (nd if isinstance(nd, list) else [])
                    if isinstance(x, dict) and x.get("component") and x["component"] not in ids]
            ids.append("REF")
            dfr = concl.get("deferred") if isinstance(concl, dict) else None
            ids += [x["id"] for x in (dfr if isinstance(dfr, list) else []) if isinstance(x, dict) and x.get("id") and x["id"] not in ids]
        else:
            ids = [d["id"] for d in deliverables(scope) if d.get("id")] + component_ids(scope, "exclude")
            # D9 C-SEARCH: a component (include or exclude) whose research is not done needs a red-team answer too.
            for c in scope.get("components", []):
                rr = c.get("ref_research") if isinstance(c, dict) else None
                if isinstance(rr, dict) and rr.get("status") != "done" and c.get("id") and c["id"] not in ids:
                    ids.append(c["id"])
        for sid in ids:
            if not any(re.search(rf"(?<![\w-]){re.escape(sid)}(?![\w-])", ln) for ln in scope_lines):
                out.append(f"scope:{sid}")
    return out


# Tasks created from this date on must carry a reviewed set (`REVIEWED-CASES:` / `REVIEWED-WPS:`) in the red-team files.
REVIEWED_SET_SINCE = "2026-11-09T00:00:00Z"
_RT_REVIEWED_RE = re.compile(r"^REVIEWED-(CASES|WPS):[ \t]*(.*)$")


def _redteam_unreviewed(task_dir: Path, case_ids: set[str]) -> list[str]:
    """`RT-OPEN NEW <id> red-team` for each testset case and `wp/WP*.md` brief that no `REVIEWED-CASES:` / `REVIEWED-WPS:` line of
    any testset-redteam*.md names (a delta file adds its own lines); `RT-OPEN REVIEWED-SET red-team` when a task created from
    REVIEWED_SET_SINCE on has a red-team file and no such line (an older task passes). Nothing without a red-team file or
    after REDTEAM-FAILED (implement proceeds then)."""
    seen_file, failed, _cats, _scope = _redteam_coverage(task_dir)
    if not seen_file or failed:
        return []
    any_line = False
    reviewed: dict[str, set[str]] = {"CASES": set(), "WPS": set()}
    for f in sorted(task_dir.glob("testset-redteam*.md")):
        try:
            lines = f.read_bytes().decode("utf-8", errors="replace").replace("\r", "").split("\n")
        except OSError:
            continue
        for line in lines:
            m = _RT_REVIEWED_RE.match(line)
            if m:
                any_line = True
                reviewed[m.group(1)].update(t for t in re.split(r"[,\s]+", m.group(2).strip()) if t and t.lower() != "none")
    if not any_line:
        try:
            created = str(json.loads((task_dir / "task.json").read_text(encoding="utf-8")).get("createdTs") or "")
        except (OSError, ValueError, AttributeError):
            created = ""
        return ["RT-OPEN REVIEWED-SET red-team"] if created >= REVIEWED_SET_SINCE else []
    out = [f"RT-OPEN NEW {c} red-team" for c in sorted(case_ids) if c not in reviewed["CASES"]]
    wps = sorted(p.stem for p in (task_dir / "wp").glob("WP*.md")) if (task_dir / "wp").is_dir() else []
    out += [f"RT-OPEN NEW {w} red-team" for w in wps if w not in reviewed["WPS"]]
    return out


def _rt_has(text: str, rid: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(rid)}(?![\w-])", text) is not None


# A plan.md section 12 block is attributed to a report by a `Red-team disposition` heading line (a `#` heading or a
# bold line) that names `testset-redteam*.md` in backticks; rows before any such line are unattributed (older reports).
_RT_SEG_HEAD_RE = re.compile(r"^(?:#{1,6}\s+|\*\*).*Red-team disposition")
_RT_SEG_FILE_RE = re.compile(r"`(testset-redteam[\w.-]*\.md)`")


def _rt_line_owners(plan_lines: list[str]) -> list[str | None]:
    """Per plan line: the report file its segment names (first backticked name on the segment heading), else None."""
    owner: str | None = None
    out: list[str | None] = []
    for ln in plan_lines:
        if _RT_SEG_HEAD_RE.match(ln.lstrip()):
            fm = _RT_SEG_FILE_RE.search(ln)
            owner = fm.group(1) if fm else None
        out.append(owner)
    return out


def _rt_row_lines(plan_lines: list[str], owners: list[str | None], row: dict, rows: list[dict]) -> list[str]:
    """Plan lines that may answer `row`. An id one report alone defines keeps the whole-section match. An id several reports define is answered only by a row
    in a segment naming this report; an unattributed row answers it only when no other sharing report lacks an own row."""
    rid = row["id"]
    sharing = sorted({r["file"] for r in rows if r["id"] == rid and r.get("file")})
    if len(sharing) < 2 or not row.get("file"):
        return plan_lines
    own = {f for f in sharing if any(o == f and _rt_has(ln, rid) for ln, o in zip(plan_lines, owners))}
    lacking = [f for f in sharing if f not in own]
    keep = [ln for ln, o in zip(plan_lines, owners) if o == row["file"]]
    if len(lacking) == 1 and lacking[0] == row["file"]:
        keep += [ln for ln, o in zip(plan_lines, owners) if o is None]
    return keep


def cmd_redteam(args: argparse.Namespace) -> int:
    """Split red-team DEMANDs into dispose/checklist buckets; --verify lists undispositioned ids. Never writes."""
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return 1
    rows = _redteam_parse(task_dir)
    # Cap plan's disposition load: BLOCK first, then HIGH/untagged (stable file order); overflow -> check. `scope` rows are never capped.
    capped = [r for r in rows if r["bucket"] == "dispose" and not r["unparsed"] and r["cat"] not in ("scope", "unverified")]
    capped.sort(key=lambda r: 0 if r["sev"] == "BLOCK" else 1)
    overflow = capped[RT_DISPOSE_CAP:]
    for r in overflow:
        r["bucket"] = "checklist"
    dispose = [r for r in rows if r["bucket"] == "dispose"]
    checklist = [r for r in rows if r["bucket"] == "checklist"]
    incomplete = _redteam_incomplete(task_dir)
    if not args.verify:
        untagged = sum(1 for r in rows if r["sev"] is None and not r["unparsed"])
        unparsed = sum(1 for r in rows if r["unparsed"])
        unverified = sum(1 for r in rows if r["cat"] == "unverified")
        print(f"RT-SPLIT dispose={len(dispose)} checklist={len(checklist)} untagged={untagged} unparsed={unparsed} unverified={unverified}")
        print(f"RT-CAP kept={len(capped) - len(overflow)} overflow={len(overflow)}")
        for r in dispose:
            print(f"RT-DISPOSE {r['id']} {r['sev'] or ('UNPARSED' if r['unparsed'] else 'UNTAGGED')} {r['cat']} | {r['sketch']}")
        ra_rows, ra_errs = _ra_load(task_dir)
        ra_results = _ra_results(task_dir)
        for e in ra_errs:  # plan.md §6.3 (D21): a malformed block and a fail/inconclusive RA are plan-owned ids, never capped
            print(f"RT-DISPOSE RA-FORM FORM ra | {e}")
        for e in _ra_case_id_errs(task_dir, {r["id"] for r in ra_rows}):  # t28 ruling 3: a case `ra:` id absent from the block
            print(f"RT-DISPOSE RA-FORM FORM ra | {e}")
        for row in ra_rows:
            st = _ra_state(row, ra_results)
            if st in ("fail", "inconclusive"):
                rec = ra_results[row["id"]]
                print(f"RT-DISPOSE {row['id']} {st.upper()} ra | {' '.join(str(row.get('claim') or '').split())} "
                      f"| detail={rec.get('detail') or '-'} log={task_dir / str(rec.get('log') or '')}")
        for r in checklist:
            print(f"RT-CHECKLIST {r['id']} {r['sev'] or 'UNTAGGED'} {r['cat']} | {r['sketch']}")
        for iid in incomplete:
            print(f"REDTEAM-INCOMPLETE {iid}")
        return 0

    only = args.only
    open_n = 0
    if only in (None, "plan"):
        plan_lines = _extract_plan_section(task_dir / "plan.md", _REDTEAM_DISP_HEADING_RE, include_fenced=True, all_sections=True)
        case_ids: set[str] = set()
        case_ra: dict[str, set[str]] = {}
        ts = _load_testset(task_dir)
        if isinstance(ts, dict):
            case_ids = {str(c.get("id")) for c in (ts.get("cases") or []) if isinstance(c, dict)}
            case_ra = {str(c.get("id")): set(_case_ra_ids(c)) for c in (ts.get("cases") or []) if isinstance(c, dict)}
        ra_rows, ra_errs = _ra_load(task_dir)
        ra_ids = {r["id"] for r in ra_rows}
        for line in _redteam_unreviewed(task_dir, case_ids):  # R1-rework-12: a level-2 addition red-team never saw
            print(line)
            open_n += 1
        owners = _rt_line_owners(plan_lines)
        for r in dispose:
            r_lines = _rt_row_lines(plan_lines, owners, r, rows)
            if not _rt_has("\n".join(r_lines), r["id"]):
                shared = sorted({x["file"] for x in rows if x["id"] == r["id"] and x.get("file")})
                tail = (f" id shared by {', '.join(shared)}: this report has no row of its own; put its row under a "
                        f"`Red-team disposition (..., `{r['file']}`, ...)` heading line") if len(shared) > 1 and r.get("file") else ""
                print(f"RT-OPEN {r['id']} plan{tail}")
                open_n += 1
                continue
            if r["cat"] == "scope" and not any(
                    _rt_has(ln, r["id"]) and _SCOPE_ROW_RE.search(re.sub(r"(?<![\w-])RT-[\w-]+", "", ln)) for ln in r_lines):
                print(f"RT-OPEN {r['id']} plan")
                open_n += 1
                continue
            if r["cat"] == "unverified" and not any(
                    _rt_has(ln, r["id"]) and _ASSUME_ROW_RE.search(re.sub(r"(?<![\w-])RT-[\w-]+", "", ln)) for ln in r_lines):
                print(f"RT-OPEN {r['id']} plan")
                open_n += 1
                continue
            for line in r_lines:
                if not _rt_has(line, r["id"]):
                    continue
                m = re.search(r"\b(?:extend|probe\s*->)\s+(V\w+)", line)
                m_ra = re.search(r"\bra\s*->\s*(RA-\d+)\b", line)
                if (m and m.group(1) not in case_ids) or (m_ra and m_ra.group(1) not in ra_ids):
                    print(f"RT-OPEN {r['id']} plan")
                    open_n += 1
                    break
        # plan.md §6.3 (D21-D24, RT-05): an RA id is open until its check ran for the current `check` (`unrun`) and, when it
        # did not come out ok, a plan disposition row exists (`plan`); a malformed block is `RT-OPEN RA-FORM plan <what>`.
        for e in ra_errs:
            print(f"RT-OPEN RA-FORM plan {e}")
            open_n += 1
        for e in _ra_case_id_errs(task_dir, ra_ids):  # clears only by fixing plan.md or the case, never by a disposition row
            print(f"RT-OPEN RA-FORM plan {e}")
            open_n += 1
        ra_results = _ra_results(task_dir)
        for row in ra_rows:
            st = _ra_state(row, ra_results)
            if st in ("ok", "none"):
                continue
            if st == "unrun":
                print(f"RT-OPEN {row['id']} unrun")
                open_n += 1
            elif not _ra_disposed(plan_lines, row["id"], case_ra):
                print(f"RT-OPEN {row['id']} plan")
                open_n += 1
        for did in _plan_missing_decision_ids(task_dir, repo_root):
            print(f"RT-OPEN D-LEDGER plan {did} not in .laiath/.option-pipeline/ledger.jsonl")
            open_n += 1
    if only in (None, "check"):
        fp = task_dir / "check-findings.md"
        check_text = ""
        if fp.is_file():
            check_text = "\n".join(
                ln for ln in fp.read_text(encoding="utf-8", errors="replace").replace("\r", "").split("\n")
                if _strip_list_marker(ln).startswith(("FINDING ", "RT-CLEARED "))
            )
        for r in checklist:
            if not _rt_has(check_text, r["id"]):
                print(f"RT-OPEN {r['id']} check")
                open_n += 1
        for iid in incomplete:
            if not _rt_has(check_text, iid):
                print(f"RT-OPEN {iid} check")
                open_n += 1
    print(f"RT-VERIFY open={open_n}")
    return 3 if open_n else 0


PROBE_FILE = "probe.json"
# `-sys` crate -> pkg-config lib. turbojpeg-sys is deliberately unmapped (optional feature, cmake build).
SYS_LIB_MAP = {"openssl-sys": "openssl"}
_ENV_SET_BY_TOOL = {"LAIATH_TEST_GPU", "LAIATH_CASE_CMD", "LAIATH_TASK_DIR", "LAIATH_SYNC_COMMIT", "LAIATH_SYNC_TREE", "LAIATH_VALIDATION_BASE", "LAIATH_VALIDATION_ROLE"}
_PROBE_PREFIX = {"--lib": "pkg-config:", "--model": "model:", "--env": "env:", "--py": "py:"}


def _sys_libs_from_tree(text: str) -> list[tuple[str, str]]:
    """(sys_crate, pkg-config lib) pairs for mapped `-sys` crates in `cargo tree --prefix none` output."""
    seen: list[tuple[str, str]] = []
    for line in text.splitlines():
        name = line.strip().split(" ")[0]
        if name in SYS_LIB_MAP and (name, SYS_LIB_MAP[name]) not in seen:
            seen.append((name, SYS_LIB_MAP[name]))
    return seen


def _probe_key(task_dir: Path, repo_root: Path) -> str:
    """sha256 of testset + driver files (<task>/scenarios) + laiath/Cargo.lock + referenced ci-profiles."""
    h = hashlib.sha256()
    files = [task_dir / TESTSET_FILE]
    scen = task_dir / "scenarios"
    if scen.is_dir():
        files += sorted(p for p in scen.rglob("*")
                        if p.is_file() and "__pycache__" not in p.relative_to(scen).parts and p.suffix != ".pyc")
    files.append(repo_root / "laiath" / "Cargo.lock")
    ts = _load_testset(task_dir)
    profs = {c["server"].get("profile") for c in (ts or {}).get("cases") or []
             if isinstance(c, dict) and isinstance(c.get("server"), dict)
             and isinstance(c["server"].get("profile"), str)}
    files += [repo_root / "workloads" / "ci-profiles" / f"{x}.json"
              for x in sorted(x for x in profs if x and x != "none")]
    for p in files:
        h.update(p.name.encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def _probe_state(task_dir: Path, key: str) -> list[str]:
    """Failing/missing probe items for `key`; empty list = probe clean."""
    try:
        rec = json.loads((task_dir / PROBE_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ["no-probe-record"]
    if rec.get("key") != key:
        return ["stale-probe-key"]
    return [str(c.get("check")) for c in rec.get("checks") or [] if not c.get("ok")]


_DRIVER_MODEL_FLAG_RE = re.compile(r"--(?:gguf|model)[ =][\"']?([^\s\"']+)")
_DRIVER_GGUF_LIT_RE = re.compile(r"[^\s\"'=]+\.gguf\b")
_DRIVER_MODEL_DEFAULT_RE = re.compile(r"\$\{LAIATH_[A-Z0-9_]*MODEL[A-Z0-9_]*:-[^}$]*/[^}]*\}")
_BARE_VAR_RE = re.compile(r"^\$(\{\w+\}|\w+)$")


def _driver_model_paths(testset: dict, task_dir: Path | None) -> list[str]:
    """Model paths named by driver files of GPU cases without a `server:` block (literal; `${VAR:-default}` stays unexpanded)."""
    found: list[str] = []

    def add(x: str) -> None:
        if x not in found:
            found.append(x)

    for c in testset.get("cases") or []:
        if not isinstance(c, dict):
            continue
        cmd = str((c.get("run") or {}).get("cmd") or "")
        bucket, _slug = _classify_pid((c.get("provenance") or {}).get("pid", ""))
        if not cmd or isinstance(c.get("server"), dict) or _resolve_machine(c, bucket) != "gpu":
            continue
        for text in _driver_texts(cmd, task_dir):
            for x in _DRIVER_MODEL_FLAG_RE.findall(text):
                if "/" in x and not _BARE_VAR_RE.match(x) and "$" not in x:
                    add(x)
            for x in _DRIVER_GGUF_LIT_RE.findall(text):
                if "/" in x and "$" not in x:
                    add(x)
            for x in _DRIVER_MODEL_DEFAULT_RE.findall(text):
                add(x)
    return found


def _probe_script_args(testset: dict, libs: dict[str, str], task_dir: Path | None = None,
                       repo_root: Path | None = None) -> list[tuple[str, str]]:
    """Script args: --lib per mapped lib, --model per server/driver model path, --env per delivered LAIATH_* var."""
    cases = [c for c in testset.get("cases") or [] if isinstance(c, dict)]
    cmds = [str((c.get("run") or {}).get("cmd") or "") for c in cases]
    sargs: list[tuple[str, str]] = [("--lib", lib) for lib in libs]
    models: list[str] = []
    for c in cases:
        srv = c.get("server")
        if not isinstance(srv, dict):
            continue
        cands = [srv.get("model_path")]
        argv = srv.get("argv") or []
        if isinstance(argv, list):
            cands += [argv[i + 1] for i, a in enumerate(argv[:-1]) if a in ("--model", "--model-path", "--gguf")]
        found = [m for m in cands if isinstance(m, str) and "/" in m]
        for m in found:
            if m not in models:
                models.append(m)
        prof = srv.get("profile")
        if not found and isinstance(prof, str) and prof and prof != "none":
            try:
                pj = json.loads((Path(repo_root or ".") / "workloads" / "ci-profiles" / f"{prof}.json").read_text(encoding="utf-8"))
                mdir, gguf = pj["model_dir"], pj["gguf"]
                res = [f"${{LAIATH_MODEL_DIR:-}}/{mdir}/{gguf}"]
                if pj.get("mtp_gguf"):
                    res.append(f"${{LAIATH_MODEL_DIR:-}}/{mdir}/{pj['mtp_gguf']}")
            except (OSError, ValueError, KeyError, TypeError):
                res = [f"profile:{prof}:unresolved"]
            models += [m for m in res if m not in models]
    for m in _driver_model_paths(testset, task_dir):
        if m not in models:
            models.append(m)
    sargs += [("--model", m) for m in models]
    assigned = {m for cmd in cmds for m in re.findall(r"\b(LAIATH_[A-Z0-9_]+)=", cmd)}
    env_names: list[str] = []
    for cmd in cmds:
        for mt in re.finditer(r"\$(\{)?(LAIATH_[A-Z0-9_]+)(:?[-=])?", cmd):
            m = mt.group(2)
            if mt.group(1) and mt.group(3):  # ${LAIATH_X:-..} etc: defaulted, not required
                continue
            if m not in _ENV_SET_BY_TOOL and m not in assigned and m not in env_names:
                env_names.append(m)
    return sargs + [("--env", e) for e in env_names] + [("--py", m) for m in _probe_py_modules(testset, task_dir, repo_root)]


_PY_COL0_IMPORT_RE = re.compile(r"^import\s+([^#\n]+)", re.M)
_PY_COL0_FROM_RE = re.compile(r"^from\s+([A-Za-z_]\w*)[\w.]*\s+import\b", re.M)
_PY_DASH_M_RE = re.compile(r"(?:^|[\s\"'(;&|=])python3?(?:\.exe)?\s+-m\s+([A-Za-z_]\w*)")
_PY_MODULE_NAME_RE = re.compile(r"^[A-Za-z_]\w*$")


def _repo_local_modules(repo_root: Path) -> set[str]:
    """Stem of every git-tracked `*.py` plus every directory holding a tracked `__init__.py`; empty set if git fails."""
    rc, out, _err = _run_git_command(["ls-files", "*.py"], cwd=repo_root)
    names: set[str] = set()
    if rc != 0:
        return names
    for p in out.splitlines():
        pp = PurePosixPath(p.strip())
        if pp.suffix != ".py":
            continue
        names.add(pp.stem)
        if pp.name == "__init__.py" and pp.parent.name:
            names.add(pp.parent.name)
    return names


def _probe_py_modules(testset: dict, task_dir: Path | None, repo_root: Path | None) -> list[str]:
    """Third-party python modules the gpu cases' drivers import (R4, report only): column-0 absolute imports and
    `python -m X` words from the cmd and the scripts `_driver_texts` reaches; stdlib, repo-local and driver-sibling
    names excluded. Cmd paths go through `_cmd_rel_path` first so `scenarios\\drv.py` resolves (C-WINPATH)."""
    if task_dir is None:
        return []
    from validation_lint import PY_PORTABLE, _cmd_rel_path
    repo = repo_root or Path(__file__).resolve().parents[2]
    mods: list[str] = []
    local: set[str] = set()
    for c in testset.get("cases") or []:
        if not isinstance(c, dict):
            continue
        cmd = str((c.get("run") or {}).get("cmd") or "")
        bucket, _slug = _classify_pid((c.get("provenance") or {}).get("pid", ""))
        if not cmd or _resolve_machine(c, bucket) != "gpu":
            continue
        norm = re.sub(r"\S+", lambda m: _cmd_rel_path(m.group(0)) or m.group(0), cmd)
        paths: list[Path] = []
        for text in _driver_texts(norm, task_dir, paths=paths, imports=True):
            text = text.replace(PY_PORTABLE, "python")
            for m in _PY_COL0_IMPORT_RE.findall(text):
                mods += [n.strip().split(".")[0].split()[0] for n in m.split(",") if n.strip()]
            mods += _PY_COL0_FROM_RE.findall(text)
            mods += _PY_DASH_M_RE.findall(text)
        local |= {p.stem for p in paths}
    scen = task_dir / "scenarios"
    if scen.is_dir():
        local |= {p.stem for p in scen.rglob("*.py")}
    skip = set(getattr(sys, "stdlib_module_names", ())) | local
    found = sorted({m for m in mods if _PY_MODULE_NAME_RE.match(m) and m not in skip})
    if not found:
        return []
    skip = _repo_local_modules(repo)
    return [m for m in found if m not in skip]


def _probe_python_name(testset: dict) -> str:
    """The interpreter check `_parse_probe` requires: `python3` when some gpu cmd names it literally (in-flight
    testsets keep today's check list), else `python` (C-PYPORT)."""
    from validation_lint import _python3_in_cmd
    for c in testset.get("cases") or []:
        if not isinstance(c, dict):
            continue
        cmd = str((c.get("run") or {}).get("cmd") or "")
        bucket, _slug = _classify_pid((c.get("provenance") or {}).get("pid", ""))
        if cmd and _resolve_machine(c, bucket) == "gpu" and _python3_in_cmd(cmd):
            return "python3"
    return "python"


_WIN_TRIPLE = "x86_64-pc-windows-msvc"


def _probe_tree_target(box_os: str | None = None) -> str:
    """Rust triple whose dependency tree `_probe_libs` reads: the box the probe runs on when it is this Windows host
    (`LAIATH_GPU_EXEC=local`; its tree uses schannel, no openssl-sys) or a box the probe reported as Windows
    (`box_os == "windows"`, a remote Windows GPU box), else the linux GPU box."""
    if box_os == "windows" or (sys.platform == "win32" and os.environ.get("LAIATH_GPU_EXEC") == "local"):
        return _WIN_TRIPLE
    return "x86_64-unknown-linux-gnu"


def _probe_box_os(out: str) -> str | None:
    """`windows` / `linux` from the probe's `PROBE host:os ok <uname -s>` line; None when absent or unknown."""
    m = re.search(r"^PROBE host:os ok (\S+)", out, re.M)
    if not m:
        return None
    u = m.group(1)
    if u.startswith(("MINGW", "MSYS", "CYGWIN", "Windows")):
        return "windows"
    return "linux" if u == "Linux" else None


def _probe_libs(testset: dict, repo_root: Path, failures: list | None = None,
                task_dir: Path | None = None, box_os: str | None = None) -> dict[str, str]:
    """lib -> 'sys-crate via crate' for every mapped `-sys` crate in the linux tree of each `cargo test -p` crate.
    A `machine: local` case never runs on the GPU box, so its crate is skipped (as `_probe_py_modules` does)."""
    crates: list[str] = []
    for c in testset.get("cases") or []:
        cmd = str(((c or {}).get("run") or {}).get("cmd") or "") if isinstance(c, dict) else ""
        if cmd and _resolve_machine(c, _classify_pid((c.get("provenance") or {}).get("pid", ""))[0]) == "local":
            continue
        if "cargo test" in cmd:
            for m in re.findall(r"(?:-p|--package)[ =]+([\w-]+)", cmd):
                if m not in crates:
                    crates.append(m)
    libs: dict[str, str] = {}
    if not shutil.which("cargo") or not (repo_root / "laiath").is_dir():
        if failures is not None:
            failures += [{"check": f"sys-tree {c}", "ok": False, "detail": "no local cargo"} for c in crates]
        return libs
    tree_env = child_env.for_task(task_dir, dict(os.environ)) if task_dir is not None and crates else None
    for crate in crates:
        proc = subprocess.run(
            ["cargo", "tree", "-e", "normal,dev", "-p", crate, "--prefix", "none",
             "--target", _probe_tree_target(box_os)],
            cwd=repo_root / "laiath", capture_output=True, text=True, stdin=subprocess.DEVNULL,
            env=tree_env,
        )
        if proc.returncode == 0:
            for sys_crate, lib in _sys_libs_from_tree(proc.stdout):
                libs.setdefault(lib, f"{sys_crate} via {crate}")
        elif failures is not None:
            failures.append({"check": f"sys-tree {crate}", "ok": False, "detail": f"cargo tree rc={proc.returncode}"})
    return libs


def _probe_command(repo_root: Path, sargs: list[tuple[str, str]]) -> str:
    # Single line: gpu_sync_bundle.sh echoes the case cmd into one `EXEC <cmd>` line.
    # LF bytes (a core.autocrlf CRLF checkout breaks `eval`) and gzip (a ~8.8 KB argv is truncated at ~8 KB by
    # MSYS bash on a Windows host; same transport as host_ready._probe_argv).
    script = (Path(__file__).resolve().parent / "gpu_env_probe.sh").read_bytes().replace(b"\r\n", b"\n")
    b64 = base64.b64encode(gzip.compress(script, mtime=0)).decode("ascii")
    flat = " ".join(shlex.quote(x) for pair in sargs for x in pair)
    return f"sh -c 'eval \"$(echo {b64} | base64 -d | gzip -dc)\"' gpu_env_probe.sh {flat}".strip()


def _parse_probe(out: str, sargs: list[tuple[str, str]], libs: dict[str, str], py_name: str = "python3",
                 report: list[dict] | None = None) -> list[dict]:
    """One {check, ok, detail} per expected check; a missing PROBE line is a failure. `py_name` is the required
    interpreter check (`python3` or `python`, C-PYPORT). `py:<module>` results are report-only: they are appended
    to `report` (never to the returned checks) as {check, ok, detail}; a missing line is `ok: False`."""
    names = [py_name, "cargo", "cargo-fetch"] + [_PROBE_PREFIX[k] + v for k, v in sargs if k != "--py"]
    py_mods = [_PROBE_PREFIX[k] + v for k, v in sargs if k == "--py"]
    py_got: dict[str, dict] = {}
    for line in out.splitlines():
        m = re.match(r"^PROBE (py:\S+) (ok|missing)(?: (.*))?$", line.strip())
        if m and m.group(1) in py_mods:
            py_got.setdefault(m.group(1), {"check": m.group(1), "ok": m.group(2) == "ok", "detail": (m.group(3) or "").strip()})
    if report is not None:
        report += [py_got.get(n) or {"check": n, "ok": False, "detail": "no PROBE line"} for n in py_mods]
    got: dict[str, dict] = {}
    for line in out.splitlines():
        line = line.strip()
        # Match expected names (longest first): a model path may contain spaces.
        for name in sorted(names, key=len, reverse=True):
            for verdict in ("ok", "fail"):
                head = f"PROBE {name} {verdict}"
                if line == head or line.startswith(head + " "):
                    got.setdefault(name, {"ok": verdict == "ok", "detail": line[len(head):].strip()})
                    break
            else:
                continue
            break
    checks = []
    for name in names:
        r = dict(got.get(name) or {"ok": False, "detail": "no PROBE line"})
        if not r["ok"] and name.startswith("pkg-config:") and libs.get(name[11:]):
            r["detail"] = f"({libs[name[11:]]})"
        checks.append({"check": name.replace(":", " ", 1) if name.startswith(("pkg-config:", "model:", "env:")) else name,
                       "ok": r["ok"], "detail": r["detail"]})
    return checks


def _write_probe(task_dir: Path, key: str, box: str, checks: list[dict], log_text: str,
                 report: list[dict] | None = None) -> None:
    runs_dir = task_dir / RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (runs_dir / f"probe-{ts}.log").write_text(log_text, encoding="utf-8")
    rec = {"key": key, "ts": datetime.now(timezone.utc).isoformat(), "box": box, "checks": checks,
           "report": report or []}
    (task_dir / PROBE_FILE).write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")


def _gpu_sync(task_dir: Path, repo_root: Path, sync_cmd: str, commit: str, case_cmd: str,
              base_tree: bool = False, exec_wrapper: str | None = None) -> tuple[str, str]:
    """Run $LAIATH_GPU_SYNC for `commit` (`LAIATH_SYNC_TREE=base` when `base_tree`); shared by `probe` and `ra`.

    Returns (verdict, sync output): "ok" (a `SYNCED <commit>` line, infra state cleared), "target-down" (the infra
    gate aborted) or "sync-failed" (the sync failed and the target is not the cause). The caller turns the verdict
    into its own outcome."""
    ship_rel, ship_refusal = _ship_task_check(task_dir, repo_root)
    if ship_refusal:
        return "sync-failed", ship_refusal
    extra = {"LAIATH_CASE_CMD": case_cmd, "LAIATH_TASK_DIR": ship_rel,
             "LAIATH_SYNC_COMMIT": commit}
    if base_tree:
        extra["LAIATH_SYNC_TREE"] = "base"

    def _do_sync() -> tuple[bool, str]:
        rc_s, out_s = _run_shell(sync_cmd, repo_root, extra_env=extra)
        return rc_s == 0 and f"SYNCED {commit}" in [ln.strip() for ln in out_s.splitlines()], out_s

    ok_s, sync_out = _do_sync()
    if not ok_s:
        held = [sync_out]

        def _retry_sync() -> tuple[bool, str]:
            o_ok, held[0] = _do_sync()
            return o_ok, held[0]

        verdict, _o, _l = _infra_gate(task_dir, repo_root, sync_out, retry=_retry_sync)
        if verdict == "abort":
            return "target-down", held[0]
        if verdict == "not-target":
            return "sync-failed", held[0]
        sync_out = held[0]
    _infra_clear(task_dir)
    stamp_path = remote_guard.parse_sync(sync_out)["stamp"]
    if stamp_path and exec_wrapper and exec_wrapper != "local":
        verdict_s, got_s = remote_guard.check_stamp(
            lambda c: _run_gpu_exec(exec_wrapper, c, repo_root), stamp_path, commit)
        if verdict_s != "ok":
            return "sync-failed", sync_out + f"\nSTAMP-CHECK before {verdict_s} want={commit} got={got_s}\n"
    return "ok", sync_out


def cmd_probe(args: argparse.Namespace) -> int:
    """`probe <task>`: one GPU-exec call runs gpu_env_probe.sh; writes <task>/probe.json. Never gate evidence."""
    _gpu_no_ship_env()
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir() or _require_testset_file(task_dir) is None:
        return 1
    # pr-review: recorded env before LAIATH_GPU_EXEC / LAIATH_GPU_SYNC are read, intake worktree check, no confirm check
    measure_root, _pr_rc = _pr_enter(task_dir, repo_root, confirm=False)  # == repo_root unless a pr-review task
    if _pr_rc is not None:
        return _pr_rc
    testset = _load_testset(task_dir)
    if not isinstance(testset, dict):
        print("validation_status: testset is not a mapping", file=sys.stderr)
        return 1
    for _c in testset.get("cases") or []:  # optional case `requires:`; the box read is not automated (no probe hook)
        _rq = _c.get("requires") if isinstance(_c, dict) else None
        if isinstance(_rq, dict) and _rq:
            print(f"probe: requires {_c.get('id')}: " + " ".join(f"{k}={v}" for k, v in sorted(_rq.items()))
                  + " (not checked on the box)")
    box = os.environ.get("LAIATH_GPU_MACHINE", "gpu")
    tree_fail: list[dict] = []
    libs = _probe_libs(testset, measure_root, tree_fail, task_dir=task_dir)
    key = _probe_key(task_dir, measure_root)  # after the lib resolution, which may rewrite the lock file
    sargs = _probe_script_args(testset, libs, task_dir, repo_root)
    probe_cmd = _probe_command(repo_root, sargs)
    py_name = _probe_python_name(testset)

    def infra(reason: str, rc: int = 6, out: str = "") -> int:
        report: list[dict] = []
        checks = _parse_probe("", sargs, libs, py_name, report)
        for c in checks + report:
            c["detail"] = f"infra:{reason}"
        checks += tree_fail
        _write_probe(task_dir, key, box, checks, f"infra:{reason}\n{out}", report)
        print(f"probe: infra:{reason}; wrote {PROBE_FILE} (all checks failed)")
        tail = [ln for ln in out.splitlines() if ln.strip()][-3:]
        for ln in tail:  # the sync's own refusal line, not only the verdict word
            print(f"probe:   {ln}")
        return rc

    exec_wrapper = os.environ.get("LAIATH_GPU_EXEC")
    if not exec_wrapper:
        return infra("no-gpu-exec")
    if _infra_refuse_if_abort(task_dir):
        return 8
    sync_cmd = os.environ.get("LAIATH_GPU_SYNC")
    if sync_cmd:
        _rc, head, _ = _run_git_command(["rev-parse", "HEAD"], cwd=measure_root)
        head = head.strip()
        # A dirty tracked tree syncs a snapshot commit of the working tree, as a dirty case scope does in `run`
        # (the box then holds what the next case run ships); a clean tree, or a bound pr-review task, syncs HEAD.
        _rc_st, st_out, _ = _run_git_command(["status", "--porcelain", "--untracked-files=no"], cwd=measure_root)
        if _rc_st == 0 and st_out.strip() and _pr_split(measure_root) is None:
            snap = _snapshot_commit(measure_root, _snapshot_one(measure_root, ["."]))
            if not snap:
                return infra("snapshot-failed")
            head = snap
        sync_verdict, sync_out = _gpu_sync(task_dir, repo_root, sync_cmd, head, probe_cmd,
                                           exec_wrapper=exec_wrapper)
        if sync_verdict == "target-down":
            infra("target-down", rc=8, out=sync_out)
            _infra_say(_infra_abort_line(task_dir))
            return 8
        if sync_verdict == "sync-failed":
            return infra("sync-failed", out=sync_out)
        lines = [ln.strip() for ln in sync_out.splitlines()]
        for ln in lines:
            if ln.startswith("EXEC "):
                probe_cmd = ln[len("EXEC "):].strip()
    probe_cmd = _selector_export() + probe_cmd
    rc, out = _run_gpu_exec(exec_wrapper, probe_cmd, repo_root,
                            env=child_env.for_task(task_dir, dict(os.environ)) if exec_wrapper == "local" else None)
    report: list[dict] = []
    if exec_wrapper != "local":
        skew = remote_guard.clock_skew(lambda c: _run_gpu_exec(exec_wrapper, c, repo_root))
        if skew is not None:
            skew_s, rtt_s = skew
            line = remote_guard.skew_line(skew_s, rtt_s, box)
            print(line)
            report.append({"check": "clock-skew", "ok": abs(skew_s) <= remote_guard.SKEW_WARN_S, "detail": line})
    # The libs came from the linux tree; a box that reports Windows links its own (msvc) tree: a lib absent there is
    # not a requirement of that box (laiath-api: openssl-sys on linux, schannel on msvc).
    if libs and _probe_box_os(out) == "windows" and _probe_tree_target() != _WIN_TRIPLE:
        win_libs = _probe_libs(testset, measure_root, tree_fail, task_dir=task_dir, box_os="windows")
        for lib in [x for x in libs if x not in win_libs]:
            report.append({"check": f"pkg-config {lib}", "ok": True,
                           "detail": f"n/a: {libs[lib]} only in the linux tree, not in {_WIN_TRIPLE}"})
            sargs = [a for a in sargs if a != ("--lib", lib)]
            del libs[lib]
    checks = _parse_probe(out, sargs, libs, py_name, report) + tree_fail
    _write_probe(task_dir, key, box, checks, f"rc={rc}\n{out}", report)
    for c in checks:
        print(f"probe: {c['check']} {'ok' if c['ok'] else 'fail'} {c['detail']}")
    for r in report:  # report only (C-PY): never part of `bad` / the exit code / probe.json `checks`
        print(f"PROBE-REPORT {r['check']} {'ok' if r['ok'] else 'missing'}")
    bad = [c for c in checks if not c["ok"]]
    print(f"probe: {'OK' if not bad else 'FAIL'} key={key[:12]}")
    return 0 if not bad else 6


# =============================================================================
# Command: ra (plan.md `## Runtime assumptions` checks, recorded in <task>/ra-results.json)
# =============================================================================

RA_FILE = "ra-results.json"
RA_SCHEMA = "laiath.ra-results/v1"
RA_LOG_DIR = "ra"  # under <task>/runs/
RA_DEFAULT_TIMEOUT_S = 900.0
_RA_HEADING_RE = re.compile(r"^##[ \t]+(?:\d+(?:\.\d+)*\.?[ \t]+)?Runtime assumptions[ \t]*$", re.M | re.I)
_RA_SUBHEADING_RE = re.compile(r"^#{3,6}[ \t]+(?:\d+(?:\.\d+)*\.?[ \t]+)?Runtime assumptions\b", re.M | re.I)
_RA_NEXT_H2_RE = re.compile(r"^##[ \t]", re.M)
_RA_FENCE_RE = re.compile(r"^```ya?ml[^\n]*\n(.*?)^```[ \t]*$", re.M | re.S)
_RA_YAML_ROW_ID_RE = re.compile(r"^\s*-\s*id:\s*RA-\d+\b", re.M)
_RA_NONE_LINE_RE = re.compile(r"^none:[ \t]*\S", re.M)
_RA_ID_RE = re.compile(r"^RA-\d+$")
_RA_CLASSES = ("unchanged-path", "capacity", "environment", "bound")


def _ra_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _ra_text(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


_RA_LAUNCH_RE = re.compile(r"(?:^|[;&|(]\s*|\b(?:nohup|exec|setsid)\s+)(?:\S*/)?laiath-api(?:\.exe)?(?=\s|$)")
_RA_LIBPATH_RE = re.compile(r"LD_LIBRARY_PATH|server_env")


def _ra_check_form(rid: str, row: dict, errs: list[str]) -> None:
    """Form check of one row (never reads the claim text for meaning): appends `<id> <what>` to errs."""
    for key in ("claim", "why", "consequence"):
        if not _ra_text(row.get(key)):
            errs.append(f"{rid} missing or empty key '{key}'")
    if row.get("class") not in _RA_CLASSES:
        errs.append(f"{rid} class must be one of {'|'.join(_RA_CLASSES)} (got {row.get('class')!r})")
    chk = row.get("check")
    if isinstance(chk, str) and chk.strip().lower() == "none":
        reason = row.get("reason")
        if not (isinstance(reason, str) and len(reason.strip()) >= 15):
            errs.append(f"{rid} 'check: none' needs a 'reason' of at least 15 characters")
    elif isinstance(chk, dict):
        if chk.get("machine") not in ("local", "gpu"):
            errs.append(f"{rid} check.machine must be local|gpu")
        if not _ra_text(chk.get("expect")):
            errs.append(f"{rid} check.expect missing or empty")
        if "timeout_s" in chk and not (_ra_num(chk["timeout_s"]) and chk["timeout_s"] > 0):
            errs.append(f"{rid} check.timeout_s must be a number > 0")
        has_cmd, has_hold = "cmd" in chk, "hold" in chk
        if has_cmd == has_hold:
            errs.append(f"{rid} check needs exactly one of 'cmd' or 'hold'")
        elif has_cmd and not _ra_text(chk["cmd"]):
            errs.append(f"{rid} check.cmd missing or empty")
        elif has_hold:
            hold = chk["hold"]
            if not isinstance(hold, dict):
                errs.append(f"{rid} check.hold must be a mapping")
            else:
                for key in ("write", "read", "restore", "wait_source"):
                    if not _ra_text(hold.get(key)):
                        errs.append(f"{rid} check.hold.{key} missing or empty")
                if not (_ra_num(hold.get("wait_s")) and hold["wait_s"] >= 0):
                    errs.append(f"{rid} check.hold.wait_s must be a number >= 0")
    else:
        errs.append(f"{rid} check must be 'none' or a mapping")
    if isinstance(chk, dict) and chk.get("machine") == "gpu":  # R1-rework-10: the launch dry run before any GPU run
        hold_w = chk["hold"].get("write") if isinstance(chk.get("hold"), dict) else None
        for text in (chk.get("cmd"), hold_w):
            if isinstance(text, str) and _RA_LAUNCH_RE.search(text) and not _RA_LIBPATH_RE.search(text):
                errs.append(f"{rid} ra-launch-unwrapped: the check starts laiath-api without LD_LIBRARY_PATH or server_env "
                            "(the driver launch contract of validation-testset.md); the engine library does not resolve")
                break
    if "gate" in row:  # RT-R7-15: the same form check the cases and ULT cells get (validation_lint, C-OBS)
        from validation_lint import gate_record_problems  # WP17b
        cmd = chk.get("cmd") if isinstance(chk, dict) else None
        for rule, msg in gate_record_problems(row["gate"], cmd if isinstance(cmd, str) else None):
            errs.append(f"{rid}: {rule}: {msg}")
    if row.get("class") == "capacity":
        if not _ra_text(row.get("inequality")):
            errs.append(f"{rid} capacity row needs 'inequality'")
        terms = row.get("terms")
        if not isinstance(terms, list) or not terms:
            errs.append(f"{rid} capacity row needs a non-empty 'terms' list")
        else:
            for i, t in enumerate(terms):
                if not (isinstance(t, dict) and _ra_text(t.get("name")) and _ra_text(t.get("source"))
                        and t.get("value") is not None and str(t.get("value")).strip()):
                    errs.append(f"{rid} terms[{i}] needs name, value and source")


def _ra_load(task_dir: Path) -> tuple[list[dict], list[str]]:
    """The RA block of <task>/plan.md: the first fenced yaml block under the `## Runtime assumptions` heading (any
    section number), top key `ra:` (plan.md §6.1). Returns (rows, errors): `rows` are the row mappings that carry a
    string `id` (block order); `errors` are `<id> <what>` strings (`-` for the block, `#<n>` for a row with no id),
    empty when the block is well formed. No heading, no plan.md or a `none: <reason>` line -> ([], []).
    Never raises, never exits: callers print the errors in their own line format."""
    try:
        text = (task_dir / "plan.md").read_text(encoding="utf-8")
    except OSError:
        try:
            text = (task_dir / "plan-lite.md").read_text(encoding="utf-8")
        except OSError:
            return [], []
    m = _RA_HEADING_RE.search(text)
    if m:
        rest = text[m.end():]
        nxt = _RA_NEXT_H2_RE.search(rest)
        section_end = m.end() + nxt.start() if nxt else len(text)
        section = text[m.end():section_end]
        outside_text = text[:m.start()] + "\n" + text[section_end:]
    else:
        section = ""
        outside_text = text
    outside_errs: list[str] = []
    if _RA_SUBHEADING_RE.search(outside_text):
        outside_errs.append("- Runtime assumptions subheading (###..######) found outside H2 '## Runtime assumptions'")
    if any(_RA_YAML_ROW_ID_RE.search(fb.group(1)) for fb in _RA_FENCE_RE.finditer(outside_text)):
        outside_errs.append("- fenced YAML block with 'id: RA-<n>' found outside H2 '## Runtime assumptions'")
    if not m:
        return [], outside_errs
    fence = _RA_FENCE_RE.search(section)
    if not fence:
        if _RA_NONE_LINE_RE.search(section):
            return [], outside_errs
        return [], outside_errs + ["- no yaml block and no 'none: <reason>' line under the Runtime assumptions heading"]
    try:
        import yaml  # type: ignore
    except ImportError:
        return [], outside_errs + ["- pyyaml is missing: the RA block cannot be parsed"]
    try:
        data = yaml.safe_load(fence.group(1))
    except Exception as exc:  # yaml.YAMLError
        return [], outside_errs + [f"- yaml parse error: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}"]
    if not isinstance(data, dict) or "ra" not in data:
        return [], outside_errs + ["- the block needs the top key 'ra:'"]
    raw = data["ra"]
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        return [], outside_errs + ["- 'ra:' must be a list"]
    rows: list[dict] = []
    errs: list[str] = list(outside_errs)
    seen: set[str] = set()
    for i, row in enumerate(raw, 1):
        if not isinstance(row, dict):
            errs.append(f"#{i} row is not a mapping")
            continue
        rid = row.get("id")
        if not (isinstance(rid, str) and _RA_ID_RE.match(rid)):
            errs.append(f"#{i} id must look like RA-<n> (got {rid!r})")
            _ra_check_form(f"#{i}", row, errs)
            continue
        if rid in seen:
            errs.append(f"{rid} duplicate id")
        seen.add(rid)
        _ra_check_form(rid, row, errs)
        rows.append(row)
    return rows, errs


def _ra_results(task_dir: Path) -> dict:
    """`results` of <task>/ra-results.json: {RA-<n>: record}; {} when the file is missing or unreadable."""
    try:
        data = json.loads((task_dir / RA_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    res = data.get("results") if isinstance(data, dict) else None
    return res if isinstance(res, dict) else {}


def _ra_doc(task_dir: Path) -> dict:
    """{"results": {...}, "by_box": {...}} of <task>/ra-results.json; a missing file or key reads as {}."""
    try:
        data = json.loads((task_dir / RA_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    data = data if isinstance(data, dict) else {}
    res, bb = data.get("results"), data.get("by_box")
    return {"results": res if isinstance(res, dict) else {}, "by_box": bb if isinstance(bb, dict) else {}}


def _ra_save(task_dir: Path, results: dict, by_box: dict) -> bool:
    ok = _atomic_json(task_dir / RA_FILE, {"schema": RA_SCHEMA, "results": results, "by_box": by_box})
    if not ok:
        print(f"validation_status: could not write {task_dir / RA_FILE}", file=sys.stderr)
    return ok


def _ra_box_key(task_dir: Path) -> str:
    """Box key (exec id + card selector) of the box the gpu checks run on; "" when no exec wrapper is known."""
    ex = os.environ.get("LAIATH_GPU_EXEC") or _machine_facts_exec(task_dir)
    return gpu_target.box_key(ex, os.environ.get(gpu_target.SELECTOR)) if ex else ""


def _ra_prior_for_box(task_dir: Path, rid: str, results: dict, by_box: dict, bk: str) -> "dict | None":
    """Record of check `rid` for box `bk`: by_box, else a `results` record with that box_key, else a legacy record
    (no box_key) when this box owns legacy records (the primary box, or any box when no primary is recorded)."""
    rec = (by_box.get(bk) or {}).get(rid) if isinstance(by_box.get(bk), dict) else None
    if isinstance(rec, dict):
        return rec
    rec = results.get(rid)
    if not isinstance(rec, dict):
        return None
    if rec.get("box_key") == bk:
        return rec
    if "box_key" in rec:
        return None
    prim = gpu_target.boxes(task_dir).get(gpu_target.PRIMARY)
    if not prim:
        return rec
    base, _, sel = bk.partition("#")
    box = {"exec": base, "card": ({"selector": sel} if sel else None)}
    return rec if gpu_target.record_matches(box, prim) else None


def _ra_box_key_for(task_dir: Path, b: str) -> str:
    """Box key of the registry entry of box `b` ("" when `b` is not registered); reads no env."""
    ent = gpu_target.boxes(task_dir).get(b)
    ex = (ent or {}).get("LAIATH_GPU_EXEC")
    return gpu_target.box_key(ex, ent.get(gpu_target.SELECTOR)) if ex else ""


def _ra_box_unknown(task_dir: Path, b: str) -> str | None:
    """`BOX-UNKNOWN ...` (via `gpu_target.box_error`) when `b` is not a registered box of the task, else None."""
    known = gpu_target.boxes(task_dir)
    err = gpu_target.box_error(task_dir, {gpu_target.BOX_ENV: b})
    if err or b in known:
        return err
    return f"BOX-UNKNOWN {b} known={','.join(sorted(known)) or 'none'}"


@contextlib.contextmanager
def _scoped_box_env(task_dir: Path, b: str):
    """Run the body with the gpu env of box `b` (`gpu_target.apply` of the registry entry), whatever the caller's env;
    every key it touches is restored on exit, exceptions included. Unknown `b`: ValueError(BOX-UNKNOWN ...)."""
    err = _ra_box_unknown(task_dir, b)
    if err:
        raise ValueError(err)
    keys = (*gpu_target.KEYS, gpu_target.BOX_ENV)
    saved = {k: os.environ.get(k) for k in keys}
    try:
        os.environ[gpu_target.BOX_ENV] = b
        gpu_target.apply(task_dir, os.environ)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _ra_target_box(args: Any) -> str | None:
    """The non-primary box a `ra` call targets: `--box b`, else `LAIATH_GPU_BOX`; None for the primary or none."""
    b = (getattr(args, "box", None) or "").strip() or (_current_box() or "")
    return None if sweep_state.role(b) == sweep_state.PRIMARY else b


def _ra_commit(task_dir: Path, rid: str, rec: dict, bk: str, is_gpu: bool, results: dict, by_box: dict,
               box_only: bool = False) -> tuple[dict, dict]:
    """Save one record: read-modify-write of ra-results.json under `.ra-results.lock` (the file is re-read inside the
    lock, so concurrent writers keep each other's rows). `box_only` (the `ra --box` form) never writes `results`.
    -> the merged (results, by_box); past the lock cap nothing is written and the in-memory dicts are returned."""
    with _task_file_lock(task_dir / ".ra-results.lock", _SWEEP_LOCK_CAP_S) as waited:
        locked = waited is not None
        if locked:
            doc = _ra_doc(task_dir)
            results, by_box = doc["results"], doc["by_box"]
        else:
            print(f"validation_status: ra-results.json lock held past {_SWEEP_LOCK_CAP_S:g}s: {rid} not saved",
                  file=sys.stderr)
        if is_gpu and bk and not box_only:
            _ra_keep_legacy(task_dir, rid, results, by_box)
        if not box_only:
            results[rid] = rec
        if is_gpu and bk:
            by_box.setdefault(bk, {})[rid] = rec
        if locked:
            _ra_save(task_dir, results, by_box)
    return results, by_box


def _ra_keep_legacy(task_dir: Path, rid: str, results: dict, by_box: dict) -> None:
    """Before another box overwrites `results[rid]`: a legacy record (no box_key) belongs to the primary box; park it
    in by_box[<primary key>] so the primary box keeps its sync-free re-read (HG-036)."""
    old = results.get(rid)
    if not isinstance(old, dict) or "box_key" in old:
        return
    prim = gpu_target.boxes(task_dir).get(gpu_target.PRIMARY)
    if not prim:
        return
    pk = gpu_target.box_key(prim.get("LAIATH_GPU_EXEC"), prim.get(gpu_target.SELECTOR))
    if pk:
        by_box.setdefault(pk, {}).setdefault(rid, dict(old, box_key=pk))


def _ra_key(check: Any) -> str:
    """Freshness key: sha256 of the canonical JSON of the row's `check` only (claim / why edits do not re-run)."""
    return hashlib.sha256(json.dumps(check, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _last_line(out: str) -> str:
    """Last non-empty output line, cut to 160 characters ('' when there is none)."""
    for ln in reversed((out or "").replace("\r", "").splitlines()):
        if ln.strip():
            return ln.strip()[:160]
    return ""


def _ra_outcome(rc: int, out: str, expect: str) -> tuple[str, str]:
    """ok = rc 0 and `expect` found; inconclusive = could not execute (rc 124 timeout, 126, 127); fail = the rest, with
    the last non-empty output line in the detail (`expect-missing; last: <line>`) so a failed row names its cause."""
    if rc == 124:
        return "inconclusive", "timeout"
    if rc in (126, 127):
        return "inconclusive", f"rc={rc}"
    if rc == 0 and expect in out:
        return "ok", ""
    detail = f"rc={rc}" if rc != 0 else "expect-missing"
    last = _last_line(out)
    return "fail", (f"{detail}; last: {last}" if last else detail)


def _ra_write_log(task_dir: Path, rid: str, lines: list[str]) -> str:
    d = task_dir / RUNS_DIR / RA_LOG_DIR
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{rid}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.relative_to(task_dir).as_posix()


def _local_tree_is_base(repo_root: Path, base_sha: str) -> bool:
    """True when HEAD is `base_sha` and the working tree is clean (the task directory aside: the plan and the RA logs live there)."""
    rc_h, out_h, _ = _run_git_command(["rev-parse", "HEAD"], cwd=repo_root)
    if rc_h != 0 or out_h.strip() != base_sha:
        return False
    rc_s, out_s, _ = _run_git_command(["status", "--porcelain", "--", ".", ":(exclude).laiath/tasks"], cwd=repo_root)
    return rc_s == 0 and not out_s.strip()


def _machine_facts_exec(task_dir: Path) -> str:
    """The exec wrapper `scope/machine-facts.json` recorded (`target.exec`) when `LAIATH_GPU_EXEC` is unset: the target the scope stage
    already probed, so an RA row does not report `no-exec-target` for a task that has one. "" when the file or the field is absent."""
    try:
        data = json.loads((Path(task_dir) / "scope" / "machine-facts.json").read_text(encoding="utf-8"))
        val = (data.get("target") or {}).get("exec")
    except (OSError, ValueError, AttributeError, TypeError):
        return ""
    return val.strip() if isinstance(val, str) else ""


def _ra_prepare(chk: dict, task_dir: Path, repo_root: Path, head: str, lines: list[str],
                sync: bool = True, ctx: dict | None = None) -> tuple[Any, str, str]:
    """-> (run(cmd) -> (rc, out) | None, why it cannot run, commit the check runs against).

    local: `_run_shell` in the repo root (the base tree for product code before the first implement).
    gpu: sync of the base tree (`LAIATH_SYNC_TREE=base`, as `run --at-base`; `probe`'s helper; no `LAIATH_GPU_SYNC` = `no-sync`) then `_run_gpu_exec`.
    The default sync of `LAIATH_GPU_EXEC=local` (this box is the target) holds only when HEAD is base and the tree is clean,
    else `local-tree-not-base`. `sync=False` (the environment re-read before a case) runs on the box as it is, with no sync,
    in the tree the recorded `ra` run used: `ctx["exec_prefix"]` (the sync's `cd '<tree>' && `, stored in the record) in,
    and the sync path writes it back into `ctx` (a repo-relative helper in the check needs that tree as cwd)."""
    ctx = {} if ctx is None else ctx
    timeout = float(chk.get("timeout_s") or RA_DEFAULT_TIMEOUT_S)
    measure_root = _PR_TREES[1] if _PR_TREES else repo_root  # pr-review: the intake worktree (set by `_pr_enter`)
    if chk["machine"] == "local":
        scrubbed = child_env.for_task(task_dir, dict(os.environ))
        return (lambda c: _run_shell(c, measure_root, timeout=timeout, phase="ra", base_env=scrubbed)), "", head
    exec_wrapper = os.environ.get("LAIATH_GPU_EXEC") or _machine_facts_exec(task_dir)
    if not exec_wrapper:
        return None, "no-exec-target", head
    if not sync:
        tree = str(ctx.get("exec_prefix") or "")
        tree = tree if tree.startswith("cd ") and tree.rstrip().endswith("&&") else ""
        if tree:
            lines.append(f"[ra] re-read in the recorded ra tree: {tree}")

        def run_as_is(c: str) -> tuple[int, str]:
            return _run_gpu_exec(exec_wrapper, f"export LAIATH_TEST_GPU=1; {tree}{c}", repo_root, timeout=timeout)

        return run_as_is, "", head
    base = _resolve_required_base(argparse.Namespace(base=None), measure_root, task_dir)
    rc_b, out_b, _ = _run_git_command(["rev-parse", "--verify", f"{base}^{{commit}}"], cwd=measure_root) if base else (1, "", "")
    base_sha = out_b.strip() if rc_b == 0 else ""
    if not base_sha:
        return None, "no-base", head
    sync_cmd = os.environ.get("LAIATH_GPU_SYNC")
    if not sync_cmd and exec_wrapper == "local":
        if not _local_tree_is_base(repo_root, base_sha):  # the echo would claim base evidence for another tree
            return None, "local-tree-not-base", base_sha
        sync_cmd = f"echo 'SYNCED {base_sha}'"
    if not sync_cmd:  # no sync: the box holds an unknown tree, an `ok` would claim base evidence it lacks
        return None, "no-sync", base_sha
    first = chk["hold"]["write"] if "hold" in chk else chk["cmd"]
    verdict, sync_out = _gpu_sync(task_dir, repo_root, sync_cmd, base_sha, first, base_tree=True)
    lines.append(f"[sync] verdict={verdict}\n{sync_out}")
    if verdict != "ok":
        if verdict == "target-down":
            _infra_say(_infra_abort_line(task_dir))
        return None, verdict, base_sha
    override = ""  # the sync's `EXEC cd <synced base tree> && <cmd>` line (same parse as `cmd_probe`); every step runs in that tree
    for ln in sync_out.splitlines():
        if ln.strip().startswith("EXEC "):
            override = ln.strip()[len("EXEC "):].strip()
    prefix = ""
    if override:
        # a multi-line command (heredoc) prints on several lines: the EXEC line holds only its first line (HG-073)
        head = next((ln.strip() for ln in first.splitlines() if ln.strip()), "")
        if head and override.endswith(head):
            prefix = override[:-len(head)]
        elif first[:1].isspace() and override.rstrip().endswith("&&"):  # the command starts on the next line
            prefix = override.rstrip() + " "
        else:
            lines.append(f"[sync] EXEC line does not end with the first RA command: {override}")
            return None, "exec-override", base_sha
    ctx["exec_prefix"] = prefix
    role = f"export LAIATH_VALIDATION_ROLE=base LAIATH_VALIDATION_BASE={shlex.quote(base_sha)}; "

    def run(c: str) -> tuple[int, str]:
        return _run_gpu_exec(exec_wrapper, f"export LAIATH_TEST_GPU=1; {role}{prefix}{c}", repo_root, timeout=timeout)

    return run, "", base_sha


def _ra_run_hold(chk: dict, run: Any, lines: list[str], rec: dict) -> tuple[str, str]:
    """Hold form: write, wait `wait_s`, read (match `expect`), restore ALWAYS (finally); `restore_rc` goes into rec."""
    h = chk["hold"]
    rec["restore_rc"] = None
    try:
        rc_w, out_w = run(h["write"])
        lines.append(f"[write] {h['write']}\nrc={rc_w}\n{out_w}")
        if rc_w != 0:
            return "fail", f"write rc={rc_w}"
        time.sleep(float(h["wait_s"]))
        rc_r, out_r = run(h["read"])
        lines.append(f"[read after {h['wait_s']}s] {h['read']}\nrc={rc_r}\n{out_r}")
        return _ra_outcome(rc_r, out_r, chk["expect"])
    finally:
        try:
            rc_x, out_x = run(h["restore"])
            rec["restore_rc"] = rc_x
            lines.append(f"[restore] {h['restore']}\nrc={rc_x}\n{out_x}")
        except OSError as exc:
            lines.append(f"[restore] {h['restore']}\nnot run: {exc}")


def _ra_run_row(row: dict, task_dir: Path, repo_root: Path, head: str, sync: bool = True,
                prior: dict | None = None, box_key: str = "") -> dict:
    """Run one row's check and return its record {outcome, detail, log, key, commit, machine, ts[, restore_rc, exec_prefix]}.
    `prior` (the re-read, sync=False): the current record of this check; its `exec_prefix` is the tree the re-read runs in."""
    chk, rid = row["check"], row["id"]
    ts = _utc_iso()
    lines = [f"[ra] id={rid} machine={chk['machine']} ts={ts}"]
    rec: dict[str, Any] = {"outcome": "inconclusive", "detail": "", "key": _ra_key(chk), "commit": head,
                           "machine": chk["machine"], "ts": ts}
    if chk["machine"] == "gpu" and box_key:
        rec["box_key"] = box_key
    ctx: dict[str, str] = {}
    if isinstance(prior, dict) and prior.get("key") == rec["key"] and prior.get("exec_prefix"):
        ctx["exec_prefix"] = str(prior["exec_prefix"])
    try:
        run, why, rec["commit"] = _ra_prepare(chk, task_dir, repo_root, head, lines, sync=sync, ctx=ctx)
        if ctx.get("exec_prefix"):
            rec["exec_prefix"] = ctx["exec_prefix"]
        if run is None:
            rec["detail"] = why
            lines.append(f"[ra] not run: {why}")
        elif "hold" in chk:
            rec["outcome"], rec["detail"] = _ra_run_hold(chk, run, lines, rec)
        else:
            rc, out = run(chk["cmd"])
            lines.append(f"[cmd] {chk['cmd']}\nrc={rc}\n{out}")
            rec["outcome"], rec["detail"] = _ra_outcome(rc, out, chk["expect"])
            if rec["outcome"] == "ok":  # C-SKIP: a check whose test skipped itself proves nothing
                skip = _self_skip_reason(out, _gate_skip(row))
                if skip:
                    rec["outcome"], rec["detail"] = "inconclusive", f"env-skipped: {skip}"
    except OSError as exc:  # the shell could not be started (no bash): RT-04, never a traceback
        rec["outcome"], rec["detail"] = "inconclusive", f"no-shell: {exc}"
        lines.append(f"[ra] could not start the shell: {exc}")
    lines.append(f"[ra] outcome={rec['outcome']} detail={rec['detail']}")
    rec["log"] = _ra_write_log(task_dir, rid, lines)
    return rec


def _ra_state(row: dict, results: dict, task_dir: Path | None = None, by_box: dict | None = None,
              box: str | None = None) -> str:
    """State of one RA row against the recorded results (plan.md §6.7): `none` (no runnable check), `unrun` (no record whose
    `key` equals `_ra_key(check)`, whatever its outcome), else the current record's outcome (`ok|fail|inconclusive`).
    A fail/inconclusive record for the current check is its outcome, never `unrun` (`cmd_ra` FRESH is the narrower rule).
    With a non-primary `box` (and `task_dir`), a gpu row reads that box's record (`_ra_prior_for_box`); every other row
    reads top-level `results` (box-independent)."""
    chk = row.get("check")
    if not isinstance(chk, dict):
        return "none"
    if box and task_dir is not None and sweep_state.role(box) != sweep_state.PRIMARY and chk.get("machine") == "gpu":
        rec = _ra_prior_for_box(task_dir, row.get("id"), results, by_box or {}, _ra_box_key_for(task_dir, box))
    else:
        rec = results.get(row.get("id"))
    if not (isinstance(rec, dict) and rec.get("key") == _ra_key(chk)):
        return "unrun"
    return str(rec.get("outcome"))


def _ra_unmet(task_dir: Path, ra_ids: list[str], box: str | None = None) -> list[str]:
    """`RA-<n>:<outcome|unrun|unknown>` for each listed id that is not ok: `unknown` = no such row in the plan.md RA block.
    A row with `check: none` has nothing to verify and never blocks. `box` (non-primary): gpu rows read that box's record."""
    if not ra_ids:
        return []
    rows, _errs = _ra_load(task_dir)
    by_id = {r["id"]: r for r in rows}
    if box:
        doc = _ra_doc(task_dir)
        results, by_box = doc["results"], doc["by_box"]
    else:
        results, by_box = _ra_results(task_dir), {}
    out: list[str] = []
    for rid in ra_ids:
        row = by_id.get(rid)
        if row is None:
            out.append(f"{rid}:unknown")
            continue
        st = _ra_state(row, results, task_dir, by_box, box)
        if st not in ("ok", "none"):
            out.append(f"{rid}:{st}")
    return out


def _ra_recheck_env(task_dir: Path, repo_root: Path, ra_ids: list[str], reread: set | None = None) -> list[str]:
    """Whole-run cover of environment RAs (plan.md §6.3, RT-S05): re-run each listed `class: environment` row whose check
    is a read (form a, `cmd`; a hold row writes host state and is never re-run here) through `_ra_run_row`, record it in
    ra-results.json, and return `RA-<n>:<outcome> (<detail>; log <path>)` for each that is not ok. A listed row whose
    form is broken cannot be verified and is returned as `RA-<n>:form`. `reread` (when given) collects the ids re-read
    here, so the caller judges them by this run's own outcome, not by a file a concurrent box may have rewritten.
    A registered non-primary box (`LAIATH_GPU_BOX`) records under its box key only (as `ra --box`), never in the
    primary's top-level `results` (HG-007 follow-up: a concurrent gpu0 sweep overwrote the primary's RA records)."""
    if not ra_ids:
        return []
    box_only = _my_box() is not None
    rows, errs = _ra_load(task_dir)
    bad = {e.split()[0] for e in errs if e.split()}
    by_id = {r["id"]: r for r in rows}
    refused: list[str] = []
    results: dict | None = None
    by_box: dict = {}
    bk = ""
    head = ""
    for rid in ra_ids:
        row = by_id.get(rid)
        if row is None:
            continue  # `unknown` is reported by _ra_unmet
        if rid in bad:
            refused.append(f"{rid}:form")
            continue
        chk = row.get("check")
        if row.get("class") != "environment" or not isinstance(chk, dict) or "cmd" not in chk or "hold" in chk:
            continue
        if results is None:
            doc = _ra_doc(task_dir)
            results, by_box = doc["results"], doc["by_box"]
            bk = _ra_box_key(task_dir)
            _rc, out_h, _ = _run_git_command(["rev-parse", "HEAD"], cwd=repo_root)
            head = out_h.strip()
        # R1-rework-11: no base-tree sync before a case on a box that has a record: the re-read runs in the tree the
        # recorded `ra` sync named. A gpu box with no record syncs the base tree there (`LAIATH_SYNC_TREE=base`, e.g.
        # /home/user/laiath-s2q.base), never the HEAD workdir, and records under its own box key (HG-036).
        if chk["machine"] == "gpu":
            prior = _ra_prior_for_box(task_dir, rid, results, by_box, bk)
        else:
            prior = results.get(rid)
        if chk["machine"] == "gpu" and prior is None:
            print(f"validation_status: ra re-read: {rid} no record for box {bk}: syncing the base tree there",
                  file=sys.stderr)
            rec = _ra_run_row(row, task_dir, repo_root, head, sync=True, box_key=bk)
        else:
            rec = _ra_run_row(row, task_dir, repo_root, head, sync=False, prior=prior, box_key=bk)
        results, by_box = _ra_commit(task_dir, rid, rec, bk, chk["machine"] == "gpu", results, by_box,
                                     box_only=box_only and chk["machine"] == "gpu" and bool(bk))
        if reread is not None:
            reread.add(rid)
        log = task_dir / str(rec.get("log") or "")
        print(f"validation_status: ra re-read: {rid} {rec['outcome']} log={log}", file=sys.stderr)
        if rec["outcome"] != "ok":
            refused.append(f"{rid}:{rec['outcome']} ({rec.get('detail') or '-'}; log {log})")
    return refused


# Disposition rows of plan.md `Red-team disposition` for an RA id (plan.md §6.3); the row starts with the id.
_RA_REVISE_RE = re.compile(r"revise\s*->\s*(?:WP[\w-]+|§\S+)\s*:\s*\S.{7,}")
_RA_BLOCKED_RE = re.compile(r"blocked\s*->\s*(V\d\w*(?:[ \t,]+V\d\w*)*)")
_RA_GAP_RE = re.compile(r"user gap:\s*\S.{14,}")


def _ra_disposed(plan_lines: list[str], rid: str, case_ra: dict[str, set[str]]) -> bool:
    """True when a `Red-team disposition` row `<rid> | <form>` is valid: `revise -> <WP<n>|§x>: <what>` (what >= 8 chars),
    `blocked -> V<nn>[ V<nn>]` (each named case exists and lists `ra: [<rid>]`; `case_ra` maps case id -> its ra ids) or
    `user gap: <reason>` (>= 15 chars)."""
    head = re.compile(rf"^[\s|*`>_-]*{re.escape(rid)}(?![\w-])[\s`*]*\|\s*(.*)$")
    for ln in plan_lines:
        m = head.match(ln)
        if not m:
            continue
        rest = m.group(1)
        if _RA_REVISE_RE.match(rest) or _RA_GAP_RE.match(rest):
            return True
        bm = _RA_BLOCKED_RE.match(rest)
        if bm and all(rid in case_ra.get(v, ()) for v in re.split(r"[ \t,]+", bm.group(1))):
            return True
    return False


def _ra_case_id_errs(task_dir: Path, block_ids: set[str]) -> list[str]:
    """RA-FORM lines for each testset case whose `ra:` lists an id that is not a row id of the plan.md RA block."""
    ts = _load_testset(task_dir)
    if not isinstance(ts, dict):
        return []
    errs = []
    for c in ts.get("cases") or []:
        if not isinstance(c, dict):
            continue
        for rid in _case_ra_ids(c):
            if rid not in block_ids:
                errs.append(f"case {c.get('id')} ra: {rid} not in the RA block")
    return errs


def _box_join_gate(task_dir: Path, b: str, head: str, own_pid: int | None) -> tuple[str, str, dict]:
    """Entry gate of a secondary box `b` at `head` (design-dynamic-box-join 3.2): busy check, same-card check, per-box
    sync lock, `ready_at` re-read, preflight in the box's scoped env, `write_ready` under the task-wide ready lock.
    -> (verdict, line, ra): verdict "ok" (ready, line ""), "refuse" (busy / same-card) or "fail" (preflight); on a
    non-ok verdict `line` is the `BOX-JOIN-FAIL ...` text; `ra` is the {"ok", "n"} count of the preflight (or the stored one)."""
    import box_join

    slug = sweep_state.box_slug(b)
    live = sweep_state.live_job_boxes(task_dir, exclude_pid=own_pid)
    kult_busy = globals().get("_kult_box_busy")  # WP4 helper; absent until WP4 lands
    if slug in live or (kult_busy is not None and kult_busy(task_dir, b)):
        return "refuse", f"BOX-JOIN-FAIL box={b} step=host reason=busy", {}
    bk = _ra_box_key_for(task_dir, b)
    if bk:
        known = gpu_target.boxes(task_dir)
        if gpu_target.PRIMARY in known:
            prim_key = _ra_box_key_for(task_dir, gpu_target.PRIMARY)
        else:
            mf = _machine_facts_exec(task_dir)
            prim_key = gpu_target.box_key(mf, None) if mf else ""
        keys = [prim_key] + [_ra_box_key_for(task_dir, o) for o in known
                             if o not in (b, gpu_target.PRIMARY) and sweep_state.box_slug(o) in live]
        if bk in [k for k in keys if k]:
            return "refuse", f"BOX-JOIN-FAIL box={b} step=host reason=same-card", {}
    cap = float(os.environ.get("LAIATH_BOX_SYNC_LOCK_CAP_S") or 1800)
    busy = ("refuse", f"BOX-JOIN-FAIL box={b} step=host reason=busy", {})
    with _task_file_lock(task_dir / f".box-sync.{slug}.lock", cap) as held:
        if held is None:
            return busy
        if box_join.ready_at(task_dir, b, head):
            rec = box_join._read(task_dir).get(box_join._key(task_dir, b)) or {}
            return "ok", "", box_join._ra_counts((rec.get("checks") or {}).get("ra"))
        with _scoped_box_env(task_dir, b):
            res = box_join.preflight(task_dir, b, head, run_ra=lambda box: run_ra_for_box(task_dir, box))
        if not res["ok"]:
            return "fail", box_join.fail_line(b, res), {}
        with _task_file_lock(task_dir / ".box-ready.lock", _SWEEP_LOCK_CAP_S) as rheld:
            if rheld is None:
                return busy
            box_join.write_ready(task_dir, b, head, res)
        return "ok", "", box_join._ra_counts(res["checks"].get("ra"))


def cmd_box_join(args: argparse.Namespace) -> int:
    """`box-join <task> --box <b>`: join preflight of a secondary box (box_join.py checks; busy check and locks here)."""
    import box_join

    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    b = args.box
    err = gpu_target.box_error(task_dir, {gpu_target.BOX_ENV: b})
    if err:
        print(err)
        return 2
    if b in ("", gpu_target.PRIMARY):
        print(f"box-join-primary box={b or gpu_target.PRIMARY}")
        return 2
    ent = box_join._box_entry(task_dir, b)
    if gpu_target.exec_id(ent.get("LAIATH_GPU_EXEC")) == "local":
        print(f"box-join-local box={b}")
        return 2
    if box_join._has_secret(ent.get("LAIATH_GPU_EXEC"), ent.get("LAIATH_GPU_SYNC")):
        print(f"box-join-secret box={b}")
        return 2
    head = _live_head(repo_root)
    verdict, line, ra = _box_join_gate(task_dir, b, head, None)
    if verdict != "ok":
        print(line)
        return 2 if verdict == "refuse" else 5
    ra = ra or {"ok": 0, "n": 0}
    print(f"BOX-JOIN-READY box={b} sha={head[:12]} ra={ra['ok']}/{ra['n']}")
    return 0


def _cmd_ra_box(task_dir: Path, repo_root: Path, measure_root: Path, rows: list[dict], b: str) -> int:
    """`ra --box b`: run only the `machine: gpu` rows on box `b`, write only by_box[<b's box key>] (never `results`)."""
    err = _ra_box_unknown(task_dir, b)
    if err:
        print(err, file=sys.stderr)
        return 2
    with _scoped_box_env(task_dir, b):
        bk = _ra_box_key_for(task_dir, b)
        by_box = _ra_doc(task_dir)["by_box"]
        results = _ra_doc(task_dir)["results"]
        _rc, head, _ = _run_git_command(["rev-parse", "HEAD"], cwd=measure_root)
        head = head.strip()

        def _old(r: dict) -> "dict | None":
            return _ra_prior_for_box(task_dir, r["id"], results, by_box, bk)

        todo = [r for r in rows if isinstance(r["check"], dict) and r["check"]["machine"] == "gpu"
                and not ((_old(r) or {}).get("key") == _ra_key(r["check"]) and (_old(r) or {}).get("outcome") == "ok")]
        if todo and os.environ.get("LAIATH_GPU_EXEC") and _infra_refuse_if_abort(task_dir):
            return 8
        n = {"ok": 0, "fail": 0, "inconclusive": 0, "none": 0, "fresh": 0}
        for r in rows:
            rid = r["id"]
            if not isinstance(r["check"], dict):
                print(f"RA {rid} none", flush=True)
                n["none"] += 1
                continue
            if r["check"]["machine"] != "gpu":
                print(f"RA {rid} skipped box={b} non-gpu", flush=True)
                continue
            old = _old(r)
            if isinstance(old, dict) and old.get("key") == _ra_key(r["check"]) and old.get("outcome") == "ok":
                print(f"RA {rid} FRESH", flush=True)
                n["fresh"] += 1
                continue
            rec = _ra_run_row(r, task_dir, repo_root, head, box_key=bk)
            results, by_box = _ra_commit(task_dir, rid, rec, bk, True, results, by_box, box_only=True)
            n[rec["outcome"]] += 1
            print(f"RA {rid} {rec['outcome']} log={task_dir / rec['log']}", flush=True)
            if rec["outcome"] != "ok":
                print(f"ra: {rid} {rec['outcome']}: {rec['detail']} log={task_dir / rec['log']}", file=sys.stderr, flush=True)
        print(f"RA-SUMMARY ok={n['ok']} fail={n['fail']} inconclusive={n['inconclusive']} none={n['none']} "
              f"fresh={n['fresh']}", flush=True)
        return 3 if n["fail"] or n["inconclusive"] else 0


def run_ra_for_box(task_dir: Path, box: str, ids: list[str] | None = None) -> dict:
    """Run box `b`'s gpu RA rows (all ids given, else only those missing from by_box[b]) on box `b`; -> {"ok", "total"}
    over the targeted gpu rows. Raises ValueError(BOX-UNKNOWN ...) for an unregistered box before any row runs."""
    task_dir = Path(task_dir)
    repo_root = get_repo_root()
    rows, _errs = _ra_load(task_dir)
    bad = {e.split()[0] for e in _errs if e.split()}
    gpu_rows = [r for r in rows if r["id"] not in bad and isinstance(r.get("check"), dict)
                and r["check"]["machine"] == "gpu" and (ids is None or r["id"] in ids)]
    with _scoped_box_env(task_dir, box):
        bk = _ra_box_key_for(task_dir, box)
        doc = _ra_doc(task_dir)
        results, by_box = doc["results"], doc["by_box"]
        _rc, head, _ = _run_git_command(["rev-parse", "HEAD"], cwd=repo_root)
        head = head.strip()
        ok = 0
        for r in gpu_rows:
            have = (by_box.get(bk) or {}).get(r["id"])
            if ids is None and isinstance(have, dict) and have.get("key") == _ra_key(r["check"]):
                ok += have.get("outcome") == "ok"
                continue
            rec = _ra_run_row(r, task_dir, repo_root, head, box_key=bk)
            results, by_box = _ra_commit(task_dir, r["id"], rec, bk, True, results, by_box, box_only=True)
            ok += rec["outcome"] == "ok"
    return {"ok": int(ok), "total": len(gpu_rows)}


def cmd_ra(args: argparse.Namespace) -> int:
    """`ra <task> [--id RA-<n>]`: run the plan.md RA checks whose record is missing or stale; write ra-results.json."""
    _gpu_no_ship_env()
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: no such task dir: {task_dir}", file=sys.stderr)
        return 1
    measure_root, _pr_rc = _pr_enter(task_dir, repo_root, confirm=False)  # == repo_root unless a pr-review task
    if _pr_rc is not None:
        return _pr_rc
    rows, errors = _ra_load(task_dir)
    if errors:
        for e in errors:
            print(f"RA-FORM {e}")
        return 2
    if args.id:
        rows = [r for r in rows if r["id"] == args.id]
        if not rows:
            print(f"RA-FORM {args.id} not in the RA block")
            return 2
    runnable = [r for r in rows if isinstance(r["check"], dict)]
    if not runnable:
        for r in rows:
            print(f"RA {r['id']} none")
        print("RA none")
        print(f"RA-SUMMARY ok=0 fail=0 inconclusive=0 none={len(rows)} fresh=0")
        return 0
    ra_box = _ra_target_box(args)
    if ra_box:
        return _cmd_ra_box(task_dir, repo_root, measure_root, rows, ra_box)
    doc = _ra_doc(task_dir)
    results, by_box = doc["results"], doc["by_box"]
    bk = _ra_box_key(task_dir)
    _rc, head, _ = _run_git_command(["rev-parse", "HEAD"], cwd=measure_root)
    head = head.strip()

    def _ra_old(r: dict) -> "dict | None":
        if r["check"]["machine"] == "gpu":
            return _ra_prior_for_box(task_dir, r["id"], results, by_box, bk)
        return results.get(r["id"])

    todo_gpu = [r for r in runnable if r["check"]["machine"] == "gpu"
                and not ((_ra_old(r) or {}).get("key") == _ra_key(r["check"])
                         and (_ra_old(r) or {}).get("outcome") == "ok")]
    if todo_gpu and os.environ.get("LAIATH_GPU_EXEC") and _infra_refuse_if_abort(task_dir):
        return 8
    n = {"ok": 0, "fail": 0, "inconclusive": 0, "none": 0, "fresh": 0}
    for r in rows:
        rid = r["id"]
        if not isinstance(r["check"], dict):
            print(f"RA {rid} none", flush=True)
            n["none"] += 1
            continue
        old = _ra_old(r)
        if isinstance(old, dict) and old.get("key") == _ra_key(r["check"]) and old.get("outcome") == "ok":
            print(f"RA {rid} FRESH", flush=True)
            n["fresh"] += 1
            continue
        rec = _ra_run_row(r, task_dir, repo_root, head, box_key=bk)
        results, by_box = _ra_commit(task_dir, rid, rec, bk, r["check"]["machine"] == "gpu", results, by_box)
        n[rec["outcome"]] += 1
        print(f"RA {rid} {rec['outcome']} log={task_dir / rec['log']}", flush=True)
        if rec["outcome"] != "ok":
            print(f"ra: {rid} {rec['outcome']}: {rec['detail']} log={task_dir / rec['log']}", file=sys.stderr, flush=True)
    print(f"RA-SUMMARY ok={n['ok']} fail={n['fail']} inconclusive={n['inconclusive']} none={n['none']} "
          f"fresh={n['fresh']}", flush=True)
    return 3 if n["fail"] or n["inconclusive"] else 0


def cmd_run_many(args: argparse.Namespace) -> int:
    _apply_task_gpu_target(args)
    _gpu_no_ship_env()
    samp = _RunSampler.maybe_start(get_repo_root(), _args_task_dir(args))  # machine liveness (K10) for the whole sweep
    try:
        return _cmd_run_many(args)
    finally:
        if samp is not None:
            samp.stop()


def _round_key(args: argparse.Namespace) -> str:
    """Normalised sweep selection: one round per key (the JOIN line prints `run <task> <key>`)."""
    parts = []
    if args.tier:
        parts.append(f"--tier {args.tier}")
    if args.stale:
        parts.append("--stale")
    if args.remaining:
        parts.append("--remaining")
    targets = sorted(t.strip() for t in (args.target or "").split(",") if t.strip())
    if targets:
        parts.append(f"--target {','.join(targets)}")
    if args.machine:
        parts.append(f"--machine {args.machine}")
    return " ".join(parts)


def _cmd_run_many(args: argparse.Namespace) -> int:
    """`run <task> --tier tier0|tier1|tier2|all [--stale] [--machine M]`: loop over single-case cmd_run (legacy `smoke` = tier0, `full` = all)."""
    repo_root = get_repo_root()
    args.tier = {"smoke": "tier0", "full": "all"}.get(args.tier, args.tier)
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return 1
    if _require_testset_file(task_dir) is None:
        return 1
    testset = _load_testset(task_dir)
    if not isinstance(testset, dict):
        print("validation_status: testset is not a mapping", file=sys.stderr)
        return 1
    cases = {c.get("id"): c for c in (testset.get("cases") or []) if isinstance(c, dict)}

    def tier_of(cid: str) -> str:
        return _case_tier(cases[cid])

    def heavy_of(cid: str) -> bool:
        case = cases[cid]
        return _heavy_case({**case, "pid": (case.get("provenance") or {}).get("pid", "")})

    def rank_of(cid: str) -> int:
        return {"prep": -1, "tier0": 0, "tier1": 1}.get(tier_of(cid), 2)

    # stable: tier0, tier1, tier2; heavy cases last within a tier (an `after:` prerequisite still wins, see _emit)
    ordered = sorted(cases, key=lambda cid: (rank_of(cid), heavy_of(cid)))
    smoke = [c for c in ordered if tier_of(c) == "tier0"]
    if args.tier in ("prep", "tier0", "tier1", "tier2"):
        selected = [c for c in ordered if tier_of(c) == args.tier]
    elif args.tier == "all":
        selected = ordered
    else:
        selected = None
    if args.stale or args.remaining:
        targets = [t.strip() for t in (args.target or "").split(",") if t.strip()]
        unknown = [t for t in targets if t not in cases]
        if unknown:
            print(f"validation_status: unknown --target case id(s): {', '.join(unknown)}", file=sys.stderr)
            return 1
        imp, tree = _impact(task_dir, repo_root, testset, targets)
        if not tree:
            print("validation_status: cannot snapshot the working tree for --stale/--remaining", file=sys.stderr)
            return 1
        if args.remaining:
            dirty = [c for c, case in cases.items() if _scope_dirty(repo_root, case, testset, tree)]
            if dirty:
                print(
                    f"validation_status: --remaining: commit the promoted fix first; uncommitted edits in the deps of {', '.join(dirty[:5])}"
                    f"{' ...' if len(dirty) > 5 else ''}",
                    file=sys.stderr,
                )
                return 6
            edited = _compute_status(task_dir, repo_root, testset, credit_pending=False)["summary"]["key_edits"]
            if edited:
                print(
                    f"validation_status: --remaining: promote first; unpromoted testset/driver edits in the key of {', '.join(edited)}",
                    file=sys.stderr,
                )
                return 6
            open_keys = [
                f[0] for f in _integrity_open(task_dir, _integrity_state(task_dir, repo_root, list(cases.values()), {}))
                if f[0].startswith(("driver:", "def:"))
            ]
            if open_keys:
                print(
                    f"validation_status: --remaining: key review first; open integrity items {', '.join(open_keys)}",
                    file=sys.stderr,
                )
                return 6
        working = _entries_by_id(_verify_status(task_dir, repo_root, testset, tree))

        def _last(c: str):
            return (working.get(c) or {}).get("last_outcome")

        if args.remaining:
            # Step 3 (after the fix commit): previous FAIL/INCONCLUSIVE cases, then never-run cases;
            # tier0 before tier1/tier2 (a tier1/tier2 case is refused while any tier0 case is not fresh PASS).
            selected = [c for c in cases if _last(c) != "PASS" and (selected is None or c in selected)]
            # C-SKIP route: a case whose fresh record self-skipped on this box is not re-run on the same key
            # (a placement edit changes the key); it is named for plan, not looped.
            for c in [c for c in selected
                      if (working.get(c) or {}).get("state") == "fresh" and _last(c) == "INCONCLUSIVE"
                      and (working.get(c) or {}).get("inconclusive_reason") == "env-skipped"]:
                print(f"ENV-SKIPPED {c} reason={(working.get(c) or {}).get('skip_reason') or ''}")
                selected.remove(c)
            selected.sort(key=lambda c: (rank_of(c), heavy_of(c), 0 if _last(c) in ("FAIL", "INCONCLUSIVE") else 1))
            wanted = lambda c: _last(c) != "PASS"  # noqa: E731
        else:
            stale = list(imp["to_run"])
            if args.tier in ("all", "tier1", "tier2"):
                stale += imp["deferred"]
                for e in _entries_by_id(_compute_status(task_dir, repo_root, testset)).values():
                    if (e.get("state") == "fresh" and e.get("last_outcome") == "PASS"
                            and (e.get("fresh_pass_count") or 0) < (e.get("passes_needed") or 1)
                            and e.get("id") not in stale):
                        stale.append(e.get("id"))
            selected = stale if selected is None else [c for c in selected if c in stale]
            # Step 2: regression of the not-fresh cases that last PASSed (an explicit target stays).
            # "Last PASSed" is read from the committed view (as `_impact` does), so a case that
            # regresses in this fix loop stays selected until it passes.
            committed = _entries_by_id(_compute_status(task_dir, repo_root, testset, credit_pending=False))
            wanted = lambda c: (committed.get(c) or {}).get("last_outcome") == "PASS"  # noqa: E731
            selected = [c for c in selected if wanted(c) or c in targets]
            selected.sort(key=lambda c: (rank_of(c), heavy_of(c)))
        # A tier1/tier2 case is gated on every tier0 case being fresh PASS (cmd_run tier0-red);
        # run the tier0 cases that are not fresh on this tree first instead of refusing.
        if any(tier_of(c) in ("tier1", "tier2") for c in selected):
            selected = [
                c for c in smoke
                if c not in selected and (working.get(c) or {}).get("state") != "fresh" and wanted(c)
            ] + selected

    if selected is not None:
        sweep_order: list[str] = []
        visiting: set[str] = set()

        def _emit(c: str) -> None:  # a selected prerequisite always precedes the case that runs after it
            if c in sweep_order or c in visiting:
                return
            visiting.add(c)
            for ref in cases[c].get("after") or []:
                if ref in selected:
                    _emit(ref)
            sweep_order.append(c)

        for c in selected:
            _emit(c)
        selected = sweep_order
        # A14: a model_limit case runs after its parity case (stable; no other order changes).
        _par_first: list[str] = []
        for c in selected:
            pc = (_ml_eligible(cases[c]) or {}).get("parity_case") if isinstance(cases.get(c), dict) else None
            if pc in selected and pc not in _par_first and pc != c:
                _par_first.append(pc)
            if c not in _par_first:
                _par_first.append(c)
        selected = _par_first
        # plan.md §K12: a case of an unimplemented WP is dropped (no row, no record, no effect on the exit).
        wp_pending = _wp_pending(task_dir, list(cases.values()))
        for c in selected:
            if c in wp_pending:
                print(f"UNSTARTED-WP {c} {','.join(wp_pending[c])}")
        selected = [c for c in selected if c not in wp_pending]

    rows: list[dict] = []
    for cid in selected:
        bucket, _slug = _classify_pid((cases[cid].get("provenance") or {}).get("pid", ""))
        machine = _resolve_machine(cases[cid], bucket)
        if args.machine and machine != args.machine:
            continue
        rows.append({"case": cid, "tier": tier_of(cid), "machine": machine, "result": "SKIPPED", "secs": "-", "log": "-"})

    if args.stale:
        for cid, n in imp["fresh"].items():
            if cid not in selected:
                print(f"SKIP-FRESH {cid} passes={n}")
        for cid in imp["fail_final"]:
            if cid not in selected and (args.tier in (None, "all") or tier_of(cid) == args.tier):
                print(f"FAIL-FINAL {cid}")
                print(_fail_final_next(cid, _last_log(task_dir, cid), _live_head(repo_root)[:12]))
        for cid, ev in imp.get("model_limit", {}).items():
            if cid not in selected and (args.tier in (None, "all") or tier_of(cid) == args.tier):
                print(f"MODEL-LIMIT {cid} evidence={ev}")
    stale_left = 0
    if args.stale:
        # C-STALE: the selection above is final; name the last-PASS cases that are stale in the committed view
        # and were left out (the working-tree edit does not touch them). Informational only.
        for cid, e in committed.items():
            if (e.get("state") != "fresh" and e.get("last_outcome") == "PASS"
                    and cid not in selected and cid not in imp["fail_final"] and not e.get("fail_final")
                    and cid not in wp_pending
                    and (args.tier in (None, "all") or tier_of(cid) == args.tier)):
                why = "+".join(e.get("stale_reasons") or []) or "unknown"
                print(f"STALE-NOT-SELECTED {cid} reasons={why}: stale in the committed view, not affected by the "
                      f"working-tree edit; run --tier {tier_of(cid)} or run <task> {cid}")
                stale_left += 1
    view: dict = {}
    if args.tier or args.stale or args.remaining:
        if not (args.stale or args.remaining):
            tree = _snapshot(repo_root, _all_specs(testset))
        if tree:
            view = _entries_by_id(_verify_status(task_dir, repo_root, testset, tree))
    if (args.stale or args.remaining) and args.tier in (None, "all", "prep"):
        # C-ONESHOT: a prep case with a PASS record is never selected by these sweeps; name it like a fresh case.
        for cid in cases:
            if (tier_of(cid) == "prep" and (view.get(cid) or {}).get("one_shot") and cid not in selected
                    and not (args.stale and cid in imp["fresh"])):
                print(f"SKIP-FRESH {cid} passes=1")
    memo: dict = {}
    last: dict | None = None
    stopped = False
    saw_abort = False
    env_box = (os.environ.get(gpu_target.BOX_ENV) or "").strip() or None
    box = env_box or gpu_target.PRIMARY
    role_ = sweep_state.role(env_box)
    key = _round_key(args)
    round_id: str | None = None
    rows_by: dict[str, dict] = {r["case"]: r for r in rows}
    local_ids = {r["case"] for r in rows if r["machine"] == "local"}
    skipped: set[str] = set()  # tier-gated or deferred here: never claimed again by this process
    my_box = {"box": _box_identity("gpu", os.environ.get("LAIATH_GPU_EXEC"), None, "", task_dir)}

    def _allowed(cid: str) -> bool:
        if cid in skipped:
            return False
        if role_ == sweep_state.PRIMARY:
            return True  # the primary keeps today's behaviour: it applies no `boxes:` filter (single-case `run` refuses a disallowed box, HG-019)
        _ra = _case_ra_ids(cases[cid])
        if _ra and _ra_unmet(task_dir, _ra, box=box):
            return False
        pid = (cases[cid].get("provenance") or {}).get("pid", "")
        return _box_allowed(my_box, _box_policy(cases[cid], pid), task_dir)

    _other_boxes = [b for b in (gpu_target.boxes(task_dir) or {}) if b != box]

    def _only_here(cid: str) -> bool:
        """HG-018: no other configured box may take the case (`boxes:` names none of them); claimed first."""
        pol = _box_policy(cases[cid], (cases[cid].get("provenance") or {}).get("pid", ""))
        return pol != "any" and not any(b in pol for b in _other_boxes)

    def _alive(pid, _start) -> bool:
        return bool(pid) and pid != os.getpid() and _pid_alive(int(pid))

    def _running_alive(rnd: dict) -> bool:
        return any((c.get("claim") or {}).get("state") == "running" and _alive(c["claim"].get("pid"), None)
                   for c in rnd["cases"])

    pre_head = ""
    if rows and role_ != sweep_state.PRIMARY:
        # RT-23: a secondary's busy check, locks and preflight run BEFORE the round is entered
        pre_head = _live_head(repo_root)
        _jv, _jl, _jra = _box_join_gate(task_dir, box, pre_head, os.getpid())
        if _jv != "ok":
            print(_jl, flush=True)
            return 5
    joined_new: list = []

    if rows:
        def _enter(state: dict):
            rnd = sweep_state.round_for(state, key)
            if rnd is None and role_ != sweep_state.PRIMARY:
                # a secondary never opens a round after a stop: the latest round of this key, closed stopped at this HEAD
                same = [r_ for r_ in state["rounds"] if r_.get("key") == key]
                if (same and same[-1].get("closed_reason") == "stopped"
                        and same[-1].get("head") == _live_head(repo_root)):
                    return "stopped", same[-1]
            if rnd is not None:
                if all(sweep_state._done(c) for c in rnd["cases"]):
                    sweep_state.close_round(rnd, "complete")
                    rnd = None
                elif role_ == sweep_state.PRIMARY and not _running_alive(rnd):
                    sweep_state.close_round(rnd, "superseded")
                    rnd = None
            if rnd is None:
                if role_ != sweep_state.PRIMARY and _live_head(repo_root) != pre_head:
                    return "head-moved", None
                other = sweep_state.open_round(state)
                if other is not None:
                    if _running_alive(other):
                        return "active", other
                    sweep_state.close_round(other, "superseded")
                rnd = sweep_state.new_round(state, key, _live_head(repo_root),
                                            [(r["case"], rank_of(r["case"])) for r in rows])
            known = {c["id"] for c in rnd["cases"]}
            for r in rows:  # a joined round built from another selection of the same key
                if r["case"] not in known:
                    rnd["cases"].append({"id": r["case"], "rank": rank_of(r["case"]), "claim": None})
            if role_ != sweep_state.PRIMARY:
                if rnd.get("head") != pre_head:
                    return "head-moved", None
                import box_join
                jk = box_join._key(task_dir, box)
                joined = rnd.setdefault("joined", {})
                if jk not in joined:
                    joined[jk] = {"name": box, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": pre_head}
                    joined_new.append(sum(1 for c in rnd["cases"] if not c.get("claim")))
            return "ok", rnd

        try:
            state_, rnd_ = sweep_state.mutate(task_dir, _enter, _sweep_lock(task_dir))
        except sweep_state.LockTimeout as e:
            print(f"LOCK-TIMEOUT {e}", flush=True)
            return 6
        if state_ == "head-moved":
            print(f"BOX-JOIN-FAIL box={box} step=stamp reason=head-moved", flush=True)
            return 5
        if state_ == "active":
            print(f"ROUND-ACTIVE {rnd_['id']} key={rnd_['key']}", flush=True)
            return 6
        if state_ == "stopped":
            _by = rnd_.get("stopped_by") or {}
            print(f"ROUND-STOPPED {rnd_['id']} by {_by.get('case')} box={_by.get('box')}", flush=True)
            return 6
        round_id = rnd_["id"]
        if joined_new:
            print(f"BOX-JOIN {round_id} box={box} commit={pre_head[:12]} pending={joined_new[0]}", flush=True)
        # HG-010: name every other configured box that runs nothing and could claim a case of this round, so the
        # one-execution-agent-per-box duty (validation-testset-c-execution-and-gate.md section 8 rule 7) is seen at round entry.
        try:
            _bmap = gpu_target.boxes(task_dir) or {}
            if len(_bmap) > 1:
                _busy = {box} | {(c.get("claim") or {}).get("box") for c in rnd_["cases"]
                                 if (c.get("claim") or {}).get("state") == "running"}
                _idle = sweep_state.idle_boxes(list(_bmap), _busy, sweep_state.live_job_boxes(task_dir))
                _flags = _sweep_claimable(task_dir, sweep_state.load(task_dir), _bmap) if _idle else {}
                _trel = task_dir.relative_to(repo_root).as_posix() if task_dir.is_relative_to(repo_root) else str(task_dir)
                for _b in _idle:
                    if _flags.get(_b):
                        print(f"MULTIBOX-IDLE {round_id} box={_b}: dispatch one runner: {sweep_state.box_env(_b)}"
                              f"python .laiath/scripts/validation_status.py run {_trel} {key} --detach "
                              f"(one execution agent (runner) per box; owner: validation-testset section 8 Boxes and shared sweeps)", flush=True)
        except Exception:  # noqa: BLE001 - an advisory line never stops a sweep
            pass

    def _blocker(rnd: dict, cid: str, red_only: bool) -> dict | None:
        rk = next(c["rank"] for c in rnd["cases"] if c["id"] == cid)
        for lo in rnd["cases"]:
            if lo["rank"] < rk and not sweep_state._green(lo) and (sweep_state._red(lo) or not red_only):
                return lo
        return None

    def _claim_next():
        prev: dict = {}

        def _fn(state: dict):
            rnd = next(r for r in state["rounds"] if r["id"] == round_id)
            for c in rnd["cases"]:
                cl = c.get("claim")
                if cl and cl.get("state") == "running":
                    prev[c["id"]] = dict(cl)
            after_map = {r_["case"]: list(cases[r_["case"]].get("after") or []) for r_ in rows}
            cid, verdict = sweep_state.next_claim(rnd, box, role_, _allowed, local_ids, after_map, _alive,
                                                  _only_here if _other_boxes else None)
            info: dict = {"prev": prev.get(cid), "by": rnd.get("stopped_by") or {}}
            if cid and verdict in ("claim", "released", "tier-gated"):
                sweep_state.set_claim(rnd, cid, box, os.getpid(), None)
            if cid and verdict == "tier-gated":
                lo = _blocker(rnd, cid, True)
                info["blocker"] = (lo["id"], (lo.get("claim") or {}).get("outcome")) if lo else None
                sweep_state.finish_claim(rnd, cid, "TIER-GATED", None)
            elif cid and verdict in ("barrier-wait", "barrier-held"):
                lo = _blocker(rnd, cid, False)
                info["blocker"] = (lo["id"], None) if lo else None
            return cid, verdict, info

        return sweep_state.mutate(task_dir, _fn, _sweep_lock(task_dir))

    def _claim_edit(cid: str, finish: tuple | None) -> None:
        owner = (box, os.getpid()) if role_ != sweep_state.PRIMARY else None  # a secondary finishes only its own claim

        def _fn(state: dict) -> None:
            for rnd in state["rounds"]:
                if rnd["id"] == round_id and any(c["id"] == cid for c in rnd["cases"]):
                    if finish is None:
                        sweep_state._case(rnd, cid)["claim"] = None
                    else:
                        sweep_state.finish_claim(rnd, cid, finish[0], finish[1], owner=owner)
        sweep_state.mutate(task_dir, _fn, _sweep_lock(task_dir))

    def _claim_release(cid: str) -> None:
        """Secondary box fault: hand the case back, owner-checked, after cmd_run returned for good."""
        def _fn(state: dict) -> None:
            for rnd in state["rounds"]:
                if rnd["id"] == round_id and any(c["id"] == cid for c in rnd["cases"]):
                    sweep_state.release_claim(rnd, cid, box, os.getpid())
        sweep_state.mutate(task_dir, _fn, _sweep_lock(task_dir))

    stopped_seen = False  # the claim loop saw a round another box stopped

    def _stop_round(cid: str) -> None:
        """One stop path for every box: close the round `stopped` by (`cid`, this box), then name claims still running elsewhere."""
        if round_id is None:
            return

        def _fn(state: dict) -> list:
            for rnd in state["rounds"]:
                if rnd["id"] != round_id or rnd.get("state") != "open":
                    continue
                live = [(c["id"], c["claim"].get("box")) for c in rnd["cases"]
                        if (c.get("claim") or {}).get("state") == "running" and c["claim"].get("box") != box
                        and _alive(c["claim"].get("pid"), None)]
                sweep_state.close_round(rnd, "stopped", stopped_by={"case": cid, "box": box})
                return live
            return []

        try:
            live = sweep_state.mutate(task_dir, _fn, _sweep_lock(task_dir))
        except sweep_state.LockTimeout as e:
            print(f"LOCK-TIMEOUT {e}", flush=True)
            return
        for lid, lbox in live:
            print(f"LIVE box={lbox} case={lid}", flush=True)

    left = False
    while rows and not stopped:
        if role_ != sweep_state.PRIMARY and box not in (gpu_target.boxes(task_dir) or {}):
            print(f"BOX-LEAVE {round_id} box={box} reason=unregistered", flush=True)
            left = True
            break
        try:
            cid, verdict, info = _claim_next()
        except sweep_state.LockTimeout as e:
            print(f"LOCK-TIMEOUT {e}", flush=True)
            return 6
        if cid is None:
            if verdict == "stopped":
                stopped_seen = True
                by = info.get("by") or {}
                print(f"ROUND-STOPPED {round_id} by {by.get('case')} box={by.get('box')}", flush=True)
            break
        row = rows_by.get(cid)
        if row is None:  # a case another box added to the round: run it like a selected one
            bucket, _slug = _classify_pid((cases[cid].get("provenance") or {}).get("pid", ""))
            row = {"case": cid, "tier": tier_of(cid), "machine": _resolve_machine(cases[cid], bucket),
                   "result": "SKIPPED", "secs": "-", "log": "-"}
            rows.append(row)
            rows_by[cid] = row
        if verdict == "tier-gated":
            skipped.add(cid)
            lo_id, lo_res = info.get("blocker") or ("?", None)
            lo_row = rows_by.get(lo_id) or {}
            lo_tier = lo_row.get("tier") or (tier_of(lo_id) if lo_id in cases else "?")
            lo_out = lo_row.get("result") if lo_row.get("result") not in (None, "SKIPPED") else lo_res
            print(f"TIER-GATED {cid} {row['tier']}: {lo_id} {lo_tier} {lo_out}")
            continue
        if verdict in ("barrier-wait", "barrier-held"):
            lo_id = (info.get("blocker") or ("?", None))[0]
            if verdict == "barrier-wait":
                print(f"BARRIER-WAIT {cid} on {lo_id} box={box}", flush=True)
            else:
                print(f"BARRIER-HELD {cid} by {lo_id}", flush=True)
            break
        if verdict == "released":
            pv = info.get("prev") or {}
            print(f"CLAIM-RELEASED {cid} box={pv.get('box')} pid={pv.get('pid')}", flush=True)
        e = view.get(cid) or {}
        need = e.get("passes_needed") or 1
        runs = 1 if row["tier"] == "prep" else need  # one-shot: a prep PASS is never repeated
        if e.get("state") == "fresh" and e.get("fail_final") and e.get("model_limit"):
            # A held model limit: not red, never stops a sweep, no NEXT line.
            print(f"MODEL-LIMIT {cid} evidence={_ml_evidence(e)}")
            row["result"] = "MODEL-LIMIT"
            _claim_edit(cid, ("MODEL-LIMIT", None))
            continue
        if e.get("state") == "fresh" and e.get("fail_final"):
            print(f"FAIL-FINAL {cid}")
            print(_fail_final_next(cid, _last_log(task_dir, cid), _live_head(repo_root)[:12]))
            row["result"] = "FAIL-FINAL"
            _claim_edit(cid, ("FAIL-FINAL", None))
            if row["tier"] in ("prep", "tier0"):
                stopped = True
                _stop_round(cid)
            continue
        if e.get("state") == "fresh" and e.get("last_outcome") == "PASS":
            n = e.get("fresh_pass_count") or 0
            if n >= need:
                print(f"SKIP-FRESH {cid} passes={n}")
                row["result"] = "FRESH"
                _claim_edit(cid, ("FRESH", None))
                continue
            runs = need - n
        secs = 0.0
        total = max(1, runs)
        for i in range(total):
            ns = argparse.Namespace(**vars(args))
            ns.case_id = cid
            ns.last_result = None
            ns.share_memo = memo
            ns.sweep = True
            ns._claim_round = round_id if i == total - 1 else None
            ns._claim_box = box if role_ != sweep_state.PRIMARY else None
            ns._ra_blocked = False
            rc = cmd_run(ns)
            res = getattr(ns, "last_result", None)
            if rc == 8:
                saw_abort = True
            if res is None:
                row["result"] = "BLOCKED(5)" if rc == 5 else f"REFUSED({rc})"
                break
            last = res
            row["result"] = res["outcome"]
            secs += res["duration_s"]
            row["secs"] = f"{secs:.0f}"
            row["log"] = str(res["artifact"] or "-")
            if res["outcome"] != "PASS" or rc == 4:
                break
        if role_ != sweep_state.PRIMARY:
            fault = (rc == 8 or (res is None and getattr(ns, "_ra_blocked", False))
                     or (res is not None and _box_fault(res["outcome"], res.get("inconclusive_reason"))))
            if fault:
                _claim_release(cid)
                row["result"] = "BOX-LEFT"
                print(f"BOX-LEAVE {round_id} box={box} reason=box-fault case={cid}", flush=True)
                _rs = sweep_state.load(task_dir)
                _ro = next((r_ for r_ in _rs["rounds"] if r_["id"] == round_id), None)
                if _ro is not None and _ro.get("state") == "open":
                    _trel = task_dir.relative_to(repo_root).as_posix() if task_dir.is_relative_to(repo_root) else str(task_dir)
                    print(f"NEXT: python .laiath/scripts/validation_status.py run {_trel} {key} --detach", flush=True)
                left = True
                stopped = True  # stop claiming; the round is not stopped
                continue
        _claim_edit(cid, (row["result"], None if row["log"] == "-" else row["log"]))
        if rc == 8:
            stopped = True  # infra abort: stops this process only
        elif (rc == 4 or row["result"] == "FAIL"
                or (row["tier"] in ("prep", "tier0") and row["result"] not in ("PASS", "FRESH"))):
            stopped = True
            _stop_round(cid)

    if round_id is not None:
        snap = sweep_state.load(task_dir)
        rnd = next((r_ for r_ in snap["rounds"] if r_["id"] == round_id), None)
        if rnd is not None:
            claims = {c["id"]: c.get("claim") for c in rnd["cases"]}
            multi = len({(cl or {}).get("box") for cl in claims.values() if cl}) > 1
            for r_ in rows:
                cl = claims.get(r_["case"])
                if r_["result"] == "SKIPPED" and cl and cl.get("box") != box:
                    r_["result"] = "CLAIMED"
                    if multi:
                        print(f"CLAIMED {r_['case']} box={cl.get('box')}", flush=True)
                elif r_["result"] == "SKIPPED" and stopped_seen:
                    r_["result"] = "STOPPED"
                elif r_["result"] == "SKIPPED" and r_["case"] not in skipped:
                    # HG-018: name why this box left the case unclaimed (the result itself, and so the exit, is unchanged)
                    c_ = cases[r_["case"]]
                    pol = _box_policy(c_, (c_.get("provenance") or {}).get("pid", ""))
                    ra_ = _ra_unmet(task_dir, _case_ra_ids(c_), box=box) if role_ != sweep_state.PRIMARY else []
                    pre = [p for p in c_.get("after") or [] if p in claims and not sweep_state._done({"claim": claims[p]})]
                    if role_ != sweep_state.PRIMARY and not _box_allowed(my_box, pol, task_dir):
                        r_["why"] = "boxes:" + ",".join(pol)
                    elif ra_:
                        r_["why"] = ",".join(ra_)
                    elif pre:
                        r_["why"] = "after:" + ",".join(pre)

            def _close(state: dict) -> None:
                for r2 in state["rounds"]:
                    if (r2["id"] == round_id and r2.get("state") == "open"
                            and all(sweep_state._done(c) for c in r2["cases"])):
                        sweep_state.close_round(r2, "complete")
            try:
                sweep_state.mutate(task_dir, _close, _sweep_lock(task_dir))
            except sweep_state.LockTimeout as e:
                print(f"LOCK-TIMEOUT {e}", flush=True)
            snap2 = sweep_state.load(task_dir)
            rnd2 = next((r_ for r_ in snap2["rounds"] if r_["id"] == round_id), None)
            box_map = gpu_target.boxes(task_dir) or {}
            if rnd2 is not None and rnd2.get("state") == "open" and len(box_map) > 1:
                task_rel = task_dir.relative_to(repo_root).as_posix() if task_dir.is_relative_to(repo_root) else str(task_dir)
                flags = _sweep_claimable(task_dir, snap2, box_map)
                for jbox, ok_ in flags.items():
                    if ok_:
                        print(f"JOIN {round_id} box={jbox}: run {task_rel} {key}".rstrip(), flush=True)

    print("CASE TIER MACHINE RESULT SECS LOG")
    for row in rows:
        res_ = f"{row['result']}({row['why']})" if row.get("why") else row["result"]
        print(f"{row['case']} {row['tier']} {row['machine']} {res_} {row['secs']} {row['log']}")
    if saw_abort:
        print(_infra_abort_line(task_dir))
    if any(r["result"] == "REFUSED(4)" for r in rows):
        print("hint: a tier0 case is not fresh PASS; run --tier tier0 first")
    if last is not None:
        view = "working-tree" if last.get("pending") else "committed"
        print(f"gate_ready={str(bool(last.get('gate_ready'))).lower()} (view: {view})")
    if not rows:
        if stale_left:
            print(f"no cases selected (nothing to run); {stale_left} stale case(s) not selected, see STALE-NOT-SELECTED")
        else:
            print("no cases selected (nothing to run)")
    elif all(r["result"] == "FRESH" for r in rows):
        print("all selected cases fresh PASS (nothing re-run)")
    if saw_abort:
        return 8
    # a box that left ran nothing more: a case it never claimed (SKIPPED, not tier-gated) is no failure of this process
    rc_ = 0 if all(r["result"] in ("PASS", "FRESH", "MODEL-LIMIT") for r in rows
                   if r["result"] not in ("CLAIMED", "STOPPED", "BOX-LEFT")
                   and not (left and r["result"] == "SKIPPED" and r["case"] not in skipped)) else 7
    return 5 if left and rc_ == 0 else rc_


def _summary_counts(entries: list[dict], *, apply_smoke_gate: bool) -> dict:
    """Bucket counts (WP2 §5 `summary`). Priority: blocked (has `blocked_by`,
    regardless of run state) > not_run > stale > pass/fail.

    `apply_smoke_gate=False` (the `smoke` bucket): a single fresh PASS on a
    smoke-tagged entry counts as `pass` -- matches `_smoke_red`'s own
    "smoke-red" gate, which only needs one green run before a case is
    allowed to fan out to the rest of smoke/full.

    `apply_smoke_gate=True` (the `full` bucket): any entry (a declared `passes: 2`
    case of either tier, or one R21-upgraded) with a fresh PASS but `fresh_pass_count < passes_needed` is bucketed as `not_run` (not
    `fail` -- it hasn't been proven stable yet, it isn't broken), mirroring
    `_compute_status`'s own `gate_ready` rule so that
    `full.pass == full.total` (plus no unclassified/machine/lint errors) is
    equivalent to `gate_ready` when `full` is passed ALL entries."""
    counts = {"total": 0, "pass": 0, "fail": 0, "stale": 0, "not_run": 0, "blocked": 0}
    for e in entries:
        counts["total"] += 1
        if e.get("blocked_by"):
            counts["blocked"] += 1
        elif e["state"] == "not_run":
            counts["not_run"] += 1
        elif e["state"] == "stale":
            counts["stale"] += 1
        elif (
            apply_smoke_gate
            and e.get("last_outcome") == "PASS"
            and e.get("fresh_pass_count", 0) < e.get("passes_needed", 1)
        ):
            counts["not_run"] += 1
        elif e.get("last_outcome") == "PASS":
            counts["pass"] += 1
        else:
            counts["fail"] += 1
    return counts


def _live_head(repo_root: Path) -> str:
    rc, out, _ = _run_git_command(["rev-parse", "HEAD"], cwd=_measure_root(repo_root))
    return out.strip() if rc == 0 else ""


def cmd_summary(args: argparse.Namespace) -> int:
    """Read-only: print `VALIDATION_SUMMARY {json}` (WP2 §5). Never writes
    validation-status.json/stamp — uses `_compute_status` directly.

    `tier0` = tier0 entries only (single-pass gate); `tier1` / `tier2` = their own entries;
    `all` = ALL entries (tier0 included), so `all` mirrors `gate_ready`'s own per-case rule.
    Buckets use `_case_tier`, so an old-format file entry (`smoke: true`, `tier: full`) lands correctly."""
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: task dir not found: {task_dir}", file=sys.stderr)
        return 1

    if _require_testset_file(task_dir) is None:
        return 1
    testset = _load_testset(task_dir)

    status_path = task_dir / STATUS_FILE
    status = None
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            status = None
    source = "file"
    now = _compute_status(task_dir, repo_root, testset)  # the recompute repo-ult judges with (one call per summary)
    if status is None:
        status = now
        source = "computed"
    outdated: list[str] = []
    if source == "file":
        if status.get("head_commit") != now["head_commit"]:
            outdated.append("head")
        if status["summary"]["gate_ready"] != now["summary"]["gate_ready"]:
            outdated.append("gate_ready")

        def _states(st: dict) -> dict[str, object]:
            return {e["id"]: e.get("state") for sl in st["taxonomy"].values() for es in sl.values() for e in es}

        file_states, now_states = _states(status), _states(now)
        diff_ids = [c for c in now_states if file_states.get(c) != now_states[c]]
        diff_ids += [c for c in file_states if c not in now_states]
        if diff_ids:
            outdated.append("cases:" + ",".join(diff_ids[:8]) + (f"+{len(diff_ids) - 8}" if len(diff_ids) > 8 else ""))

    tier_entries: dict[str, list[dict]] = {t: [] for t in TIERS}
    tier_entries.setdefault("prep", [])
    all_entries: list[dict] = []
    gpu_ids: set[str] = set()
    for bucket, slugs in status["taxonomy"].items():
        for entries in slugs.values():
            for e in entries:
                all_entries.append(e)
                tier_entries[_case_tier(e)].append(e)
                if bucket == GPU_E2E_BUCKET:
                    gpu_ids.add(e["id"])

    def rate(entries: list[dict]) -> dict:
        gpu = [e for e in entries if e["id"] in gpu_ids]
        return {
            "pass": _summary_counts(entries, apply_smoke_gate=False)["pass"], "total": len(entries),
            "gpu_e2e": {
                "pass": _summary_counts(gpu, apply_smoke_gate=False)["pass"], "total": len(gpu),
            },
        }

    summary = {
        "task": status["task"],
        "head": _live_head(repo_root),
        "source": source,
        "status_head": status["head_commit"],
        "gate_ready": status["summary"]["gate_ready"],
        "lint_errors": len(status["lint_errors"]),
        "prep": _summary_counts(tier_entries["prep"], apply_smoke_gate=False),
        "tier0": _summary_counts(tier_entries["tier0"], apply_smoke_gate=False),
        "tier1": _summary_counts(tier_entries["tier1"], apply_smoke_gate=True),
        "tier2": _summary_counts(tier_entries["tier2"], apply_smoke_gate=True),
        "all": _summary_counts(all_entries, apply_smoke_gate=True),
        "rates": {"all": rate(all_entries), **{t: rate(tier_entries[t]) for t in TIERS}},
        "gate_ready_now": now["summary"]["gate_ready"],
        "file_current": source == "file" and not outdated,
        "outdated": outdated,
    }
    summary["box_by_case"] = {
        e["id"]: gpu_target.box_label(e.get("box"))
        for sl in now["taxonomy"].values() for es in sl.values() for e in es
    }
    if outdated:
        print(
            f"SUMMARY-FILE-OUTDATED {','.join(outdated)} gate_ready={status['summary']['gate_ready']} "
            f"gate_ready_now={now['summary']['gate_ready']} file_head={str(status.get('head_commit') or '')[:12]} "
            f"head={str(now['head_commit'])[:12]}: run validation_status.py build {args.task_dir} to rewrite the file",
            file=sys.stderr,
        )
    if status["summary"].get("key_edits"):
        summary["key_edits"] = status["summary"]["key_edits"]
    if (task_dir / PENDING_FILE).is_file():
        tree = _snapshot(repo_root, _all_specs(testset))
        recs = _valid_pending(task_dir, repo_root, testset, tree) if tree else []
        n_pass = sum(1 for r in recs if r.get("outcome") == "PASS")
        summary["pending"] = {"runs": len(recs), "pass": n_pass, "fail": len(recs) - n_pass}
        if tree:
            vstatus = _verify_status(task_dir, repo_root, testset, tree)
            v_all = [e for sl in vstatus["taxonomy"].values() for es in sl.values() for e in es]
            summary["verify"] = {
                "tier0": _summary_counts([e for e in v_all if _case_tier(e) == "tier0"], apply_smoke_gate=False),
                "tier1": _summary_counts([e for e in v_all if _case_tier(e) == "tier1"], apply_smoke_gate=True),
                "tier2": _summary_counts([e for e in v_all if _case_tier(e) == "tier2"], apply_smoke_gate=True),
                "all": _summary_counts(v_all, apply_smoke_gate=True),
                "gate_ready": vstatus["summary"]["gate_ready"],
            }
    for e in all_entries:
        if "est_low" in e:
            print(f"EST-LOW {e['id']} est_min={e.get('est_min')} measured_min={e['est_low']}")
    print(f"VALIDATION_SUMMARY {json.dumps(summary, ensure_ascii=False)}")
    return 0


# =============================================================================
# Detached jobs: `run|probe --detach`, `wait`, hidden `_spawn` / `_job`
# (plan.md section B, contracts C1/C2). The sweep never runs inside the caller's
# Bash call: a worker outside the caller's process tree runs `main(argv)` and is
# the sole writer of `<task>/.validation-job.json`; every Claude-side process is
# a disposable observer that streams the job log (offset kept in
# `<task>/.validation-job.offset`) and returns within `--max` seconds.
# =============================================================================

JOB_FILE = ".validation-job.json"
JOB_OFFSET_FILE = ".validation-job.offset"
RUNNING_MARKER_FILE = ".validation-running.json"


def _current_box() -> str | None:
    """Box of this process: `LAIATH_GPU_BOX` stripped like `gpu_target.box_error` does; None when unset."""
    return (os.environ.get(gpu_target.BOX_ENV) or "").strip() or None


def _mk(kind: str) -> str:
    """Per-box marker file name (`job`, `offset`, `running`); the primary keeps the legacy names (WP1 `marker_names`)."""
    return sweep_state.marker_names(_current_box())[kind]


def _box_texts(box: str | None) -> tuple[str, str]:
    """(RUN-ACTIVE box text, wait env prefix): empty for the primary so its text stays byte-identical."""
    if sweep_state.role(box) == sweep_state.PRIMARY:
        return "", ""
    return f"box={box} ", f"LAIATH_GPU_BOX={box} "


def _box_args() -> tuple[str, str]:
    return _box_texts(_current_box())


def _job_file_box(path: Path) -> str:
    """Box name of a job file: `.validation-job.json` -> primary, `.validation-job.<slug>.json` -> `<slug>`."""
    stem = path.name[len(".validation-job"):-len(".json")]
    return stem[1:] if stem.startswith(".") and len(stem) > 1 else sweep_state.PRIMARY


def _live_jobs(task_dir: Path) -> list[tuple[str, dict]]:
    """Live detached jobs of every box in the task dir: [(box, job)], primary first (file order)."""
    out: list[tuple[str, dict]] = []
    for p in sweep_state.job_files(task_dir):
        try:
            job = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(job, dict) and job.get("exit_code") is None and _job_pid_alive(job):
            out.append((_job_file_box(p), job))
    return out


def _kult_box_busy(task_dir: Path, box: str | None = None) -> str | None:
    """RUN-ACTIVE line when a live multi-box repo-ult job (job `kult_boxes`) holds `box` (default: the current box)
    and that job is not `box`'s own; else None (design 2.3, R1)."""
    def norm(b):
        return sweep_state.PRIMARY if sweep_state.role(b) == sweep_state.PRIMARY else sweep_state.box_slug(b)

    want = norm(box if box is not None else _current_box())
    for own, job in _live_jobs(task_dir):
        held = job.get("kult_boxes")
        if not isinstance(held, list) or norm(own) == want:
            continue
        if want in [norm(h) for h in held if isinstance(h, str)]:
            return (f"RUN-ACTIVE box={want} job pid={job.get('pid', '?')} case=repo-ult "
                    f"(multi-box kult holds this box)")
    return None


JOB_MAX_DEFAULT = 90  # value and source: docs/harness/waiting-time-playbook.md (C4); keep the mirror equal
WAIT_MAX_CAP = 170  # value and source: docs/harness/waiting-time-playbook.md (C5); keep the mirror equal
JOB_START_WAIT_S = 30.0  # basis: a worker that has not written its job file in 30 s did not start
JOB_HEARTBEAT_DEFAULT_S = 30.0  # basis: one heartbeat per 30 s keeps the job file cheap to poll
JOB_HUNG_S = 6 * JOB_HEARTBEAT_DEFAULT_S  # basis: six missed worker heartbeats; JOB-HUNG is a report only (RT-03)
_IN_JOB = False  # True inside the worker: a `--detach` there would recurse, so it is refused


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utf8_stdio() -> None:
    """Line-buffered utf-8 stdout/stderr (the job log is read back as utf-8)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError, OSError):
            pass


def _nonneg_int(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}")
    if n < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return n


def _atomic_json(path: Path, obj: Any) -> bool:
    """tmp + os.replace. On Windows the replace fails while a reader has the target open: retry briefly."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    for _ in range(40):
        try:
            tmp.write_text(json.dumps(obj), encoding="utf-8")
            os.replace(tmp, path)
            return True
        except OSError:
            time.sleep(0.025)
    try:
        tmp.unlink()
    except OSError:
        pass
    return False


def _read_job(task_dir: Path) -> dict | None:
    """The job file: a dict, None when there is no job file, `{}` when it stays unreadable (transient)."""
    path = task_dir / _mk("job")
    for _ in range(20):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            time.sleep(0.025)
            continue
        if isinstance(data, dict):
            return data
    return {}


def _job_pid_alive(job: dict) -> bool:
    """Worker identity alive: its pid exists with the recorded `pid_start` (RT-03: a reused pid is not the worker).
    A job file without a readable `pid_start` falls back to pid liveness alone."""
    try:
        pid = int(job["pid"])
    except (KeyError, TypeError, ValueError):
        return False
    if not _pid_alive(pid):
        return False
    if sys.platform.startswith("linux"):  # a zombie (killed worker nobody reaped) is not a live worker
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return False
        except (OSError, IndexError):
            return False
    want = str(job.get("pid_start") or "")
    cur = _proc_start(pid) if want else ""
    return not (want and cur and cur != want)


def _plain_run_refused(args: argparse.Namespace) -> int | None:
    """A plain (non-detached) run/probe never starts beside a live detached job (RT-08 a): RUN-ACTIVE, exit 6."""
    task_dir = _resolve_task_dir(args.task_dir, get_repo_root())
    if not task_dir.is_dir():
        return None
    ra_box = _ra_target_box(args) if getattr(args, "command", None) == "ra" else None
    if ra_box:  # `ra --box b` writes only by_box[b]: only a live job of b refuses (WP6b1, RT-8)
        slug = sweep_state.box_slug(ra_box)
        mine = [(bx, jb) for bx, jb in _live_jobs(task_dir) if bx == slug]
        if not mine:
            return None
        box, job = mine[0]
        box_txt, env_txt = _box_texts(box)
        case = str(job.get("case") or "-")
    elif _reads_shared_state(args):  # probe, run --at-base, ra, repo-ult read shared state: any box's live job refuses (RT-31)
        live = _live_jobs(task_dir)
        if not live:
            return None
        box, job = live[0]
        if sweep_state.role(box) == sweep_state.PRIMARY:
            box = None
        box_txt, env_txt = _box_texts(box)
        case = _job_case(task_dir, job) if box == _current_box() else str(job.get("case") or "-")
    else:
        busy = _kult_box_busy(task_dir)
        if busy:
            print(busy, flush=True)
            return 6
        job = _read_job(task_dir)
        if not job or job.get("exit_code") is not None or not _job_pid_alive(job):
            return None
        box_txt, env_txt = _box_args()
        case = _job_case(task_dir, job)
    print(f"RUN-ACTIVE {box_txt}job pid={job.get('pid', '?')} case={case} "
          f"log={task_dir / str(job.get('log') or '')} - use: "
          f"{env_txt}validation_status.py wait {args.task_dir}", flush=True)
    return 6


def _reads_shared_state(args: argparse.Namespace) -> bool:
    cmd = getattr(args, "command", None)
    return cmd in ("probe", "ra", "repo-ult") or (cmd == "run" and bool(getattr(args, "at_base", False)))


def _job_hb_age_s(job: dict) -> int | None:
    try:
        t = datetime.strptime(str(job["heartbeat_at"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (KeyError, ValueError):
        return None
    return max(0, int((datetime.now(timezone.utc) - t).total_seconds()))


def _group_has_live(pgid: int) -> bool:
    """Linux: any non-zombie process in process group `pgid`."""
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if fields[0] != "Z" and fields[2] == str(pgid):
                return True
    return False


def _term_kill_children(job: dict) -> None:
    """Worker TERM/SIGBREAK: end the case group and the recorded job `child` (identity checked inside)."""
    try:
        _kill_case_group()
    except Exception:
        pass
    child = job.get("child")
    if isinstance(child, dict):
        try:
            _kill_recorded_child(child.get("pid"), child.get("start"))
        except Exception:
            pass


def _kill_recorded_child(pid: Any, start: Any) -> bool:
    """End the process group / tree recorded as (pid, start) when its identity still matches (RT-33).

    Linux: killpg TERM, 5 s, KILL. Windows: `taskkill /T /F`. A recorded pid whose start time differs now (pid
    reused) or that has no recorded start is left alone. -> True when a signal was sent."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    start = str(start or "")
    if pid <= 1 or not start:
        return False
    cur = _proc_start(pid)
    if sys.platform == "win32":
        if cur != start:
            return False
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    if cur and cur != start:
        return False
    try:
        if cur and os.getpgid(pid) != pid:  # the recorded process is not a group leader: never signal another group
            return False
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        return False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and _group_has_live(pid):
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    return True


def _kill_job_children(task_dir: Path, job: dict | None) -> str:
    """Kill the dead worker's recorded subprocess groups: the job file's `child` (any phase) and the marker's case
    leader (`child_pid` + `child_start`). -> the first killed pid as text, or `none`."""
    todo: list[tuple[Any, Any]] = []
    child = (job or {}).get("child")
    if isinstance(child, dict):
        todo.append((child.get("pid"), child.get("start")))
    marker = _marker_info(task_dir)
    if marker is not None and not _marker_pid_alive(marker):
        todo.append((marker.get("child_pid"), marker.get("child_start")))
    killed: list[int] = []
    seen: set[str] = set()
    for pid, start in todo:
        if str(pid) in seen:  # the job file and the marker both record the case leader
            continue
        seen.add(str(pid))
        if _kill_recorded_child(pid, start):
            killed.append(int(pid))
    return str(killed[0]) if killed else "none"


def _marker_info(task_dir: Path) -> dict | None:
    try:
        data = json.loads((task_dir / _mk("running")).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _marker_pid_alive(marker: dict) -> bool:
    try:
        return _pid_alive(int(marker.get("pid")))
    except (TypeError, ValueError):
        return False


def _job_case(task_dir: Path, job: dict) -> str:
    """Case being run now: the marker's case when the marker is the worker's, else the job's."""
    marker = _marker_info(task_dir)
    if marker and marker.get("pid") == job.get("pid") and marker.get("case"):
        return str(marker["case"])
    return str(job.get("case") or "-")


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _clear_job_state(task_dir: Path) -> None:
    """Drop the job file, the observer offset and a marker whose pid is dead."""
    _unlink_quiet(task_dir / _mk("job"))
    _unlink_quiet(task_dir / _mk("offset"))
    marker = _marker_info(task_dir)
    if marker is not None and not _marker_pid_alive(marker):
        _unlink_quiet(task_dir / _mk("running"))


def _detach_argv(raw: list[str]) -> list[str]:
    """The call argv without `--detach` and `--max S` / `--max=S`; nothing else is added or dropped (TL-7)."""
    out: list[str] = []
    skip = False
    for a in raw:
        if skip:
            skip = False
        elif a == "--detach":
            continue
        elif a == "--max":
            skip = True
        elif not a.startswith("--max="):
            out.append(a)
    return out


def _detached_popen(argv: list[str], **kw: Any) -> subprocess.Popen:
    """Start `argv` outside the caller's process tree (DA-3). Callers pass stdin/stdout/stderr/close_fds."""
    if sys.platform == "win32":
        # CREATE_NO_WINDOW, not DETACHED_PROCESS: the worker gets its own hidden console (still not the caller's),
        # which its git/bash children inherit; a console-less worker made every child allocate a conhost (1-2 s each).
        base = (getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
        try:
            return subprocess.Popen(argv, creationflags=base | breakaway, **kw)
        except OSError:  # the enclosing Job object forbids breakaway
            return subprocess.Popen(argv, creationflags=base, **kw)
    return subprocess.Popen(argv, start_new_session=True, **kw)


def _stream_job_log(task_dir: Path, job: dict, final: bool) -> None:
    """Print the job-log bytes after the shared offset (whole lines unless `final`), then advance the offset."""
    rel = job.get("log")
    if not rel:
        return
    pid = job.get("pid")
    offset = 0
    try:
        state = json.loads((task_dir / _mk("offset")).read_text(encoding="utf-8"))
        if isinstance(state, dict) and state.get("pid") == pid and isinstance(state.get("offset"), int):
            offset = state["offset"]
    except (OSError, ValueError):
        pass
    try:
        with open(task_dir / rel, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return
    if not final:
        data = data[: data.rfind(b"\n") + 1]
    if not data:
        return
    sys.stdout.write(data.decode("utf-8", errors="replace").replace("\r\n", "\n"))
    sys.stdout.flush()
    _atomic_json(task_dir / _mk("offset"), {"pid": pid, "offset": offset + len(data)})


def _job_elapsed_s(job: dict) -> int:
    try:
        t0 = datetime.strptime(str(job["started_at"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (KeyError, ValueError):
        return 0
    return max(0, int((datetime.now(timezone.utc) - t0).total_seconds()))


def _wait_done(task_dir: Path, job: dict) -> int:
    code = int(job["exit_code"])
    print(f"WAIT-DONE exit={code} log={task_dir / str(job.get('log') or '')}", flush=True)
    return code


def _job_lost(task_dir: Path, job: dict) -> int:
    """Worker identity is dead and wrote no exit_code: kill what it left running (recorded `child` groups), clear."""
    case = _job_case(task_dir, job)
    killed = _kill_job_children(task_dir, job)
    _clear_job_state(task_dir)
    print(f"JOB-LOST pid={job.get('pid', '?')} case={case} killed_case={killed} "
          f"log={task_dir / str(job.get('log') or '')}", flush=True)
    return 10


def _job_hung_line(task_dir: Path, job: dict, hb_age: int) -> str:
    return (f"JOB-HUNG pid={job.get('pid', '?')} case={_job_case(task_dir, job)} hb_age={hb_age}s "
            f"log={task_dir / str(job.get('log') or '')}")


def _suspect_line(task_dir: Path, job: dict, seen: set) -> None:
    """K1: print one `SUSPECT` line per (case, windows) value when the running case's liveness block has stayed
    `suspect` for two or more evidence windows. Report only: no exit-code change, nothing killed or recorded."""
    try:
        data = json.loads((task_dir / _LIVENESS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    blocks = data.get("targets") if isinstance(data, dict) and data.get("schema") == "laiath.liveness/v1" else None
    if not isinstance(blocks, dict):
        return
    running = _job_case(task_dir, job)
    for blk in blocks.values():
        if not isinstance(blk, dict) or not blk.get("case") or str(blk["case"]) != running:
            continue
        n = blk.get("suspect_windows")
        if isinstance(n, bool) or not isinstance(n, int) or n < 2 or blk.get("state") != "suspect":
            continue
        key = (running, n)
        if key in seen:
            continue
        seen.add(key)
        cap_s, started = blk.get("cap_s"), blk.get("started")
        to_cap = "none"
        if isinstance(cap_s, (int, float)) and isinstance(started, (int, float)) and not isinstance(cap_s, bool):
            to_cap = str(max(0, int(cap_s - (time.time() - started))))
        print(f"[validation_status] SUSPECT case={running} state=suspect windows={n} "
              f"quiet_s={blk.get('quiet_s', '-')} to_cap_s={to_cap} series={blk.get('series') or '-'}", flush=True)


def _wait_none(task_dir: Path) -> int:
    """No job file for this box: `OTHER-BOX-LIVE <box> pid=<p> case=<c>` (exit 11) when another box's job is live
    (RT-30, RT-42), else today's `WAIT-NONE` (exit 10)."""
    mine = _current_box()
    mine = None if sweep_state.role(mine) == sweep_state.PRIMARY else mine
    for box, job in _live_jobs(task_dir):
        if (None if sweep_state.role(box) == sweep_state.PRIMARY else box) != (
                sweep_state.box_slug(mine) if mine else None):
            print(f"OTHER-BOX-LIVE {box} pid={job.get('pid', '?')} case={job.get('case') or '-'}", flush=True)
            return 11
    print(f"WAIT-NONE task={task_dir.name}", flush=True)
    return 10


def _wait_loop(task_dir: Path, max_s: int) -> int:
    """`wait`: WAIT-ATTACH, stream the log, then WAIT-DONE (job exit code) / WAIT-RUNNING (9) / JOB-LOST (10)."""
    job = _read_job(task_dir)
    if job is None:
        return _wait_none(task_dir)
    print(f"WAIT-ATTACH pid={job.get('pid', '?')} max={max_s}", flush=True)
    t0 = time.monotonic()
    suspect_seen: set = set()
    while True:
        job = _read_job(task_dir)
        if job is None:
            return _wait_none(task_dir)
        if job:
            done = job.get("exit_code") is not None
            _stream_job_log(task_dir, job, final=done)
            if done:
                return _wait_done(task_dir, job)
            if not _job_pid_alive(job):
                again = _read_job(task_dir)  # the worker may have finished between our read and the pid check
                if again and again.get("exit_code") is not None:
                    _stream_job_log(task_dir, again, final=True)
                    return _wait_done(task_dir, again)
                _stream_job_log(task_dir, job, final=True)
                return _job_lost(task_dir, job)
            hb_age = _job_hb_age_s(job)
            if hb_age is not None and hb_age > JOB_HUNG_S:  # alive but silent: report, never clear or kill (RT-03)
                print(_job_hung_line(task_dir, job, hb_age), flush=True)
                return 10
            _suspect_line(task_dir, job, suspect_seen)
        left = max_s - (time.monotonic() - t0)
        if left <= 0:
            print(f"WAIT-RUNNING case={_job_case(task_dir, job or {})} elapsed={_job_elapsed_s(job or {})}s "
                  f"log={task_dir / str((job or {}).get('log') or '')}", flush=True)
            return 9
        time.sleep(min(0.5, left))


def _wait_max_s(requested: int | None) -> int:
    """Seconds `wait` and `--detach` observe: the default, or `--max` capped at WAIT_MAX_CAP (the cap is said on stderr)."""
    if requested is None:
        return JOB_MAX_DEFAULT
    if requested > WAIT_MAX_CAP:
        print(f"validation_status: --max {requested} capped at {WAIT_MAX_CAP} s (wait limits: see "
              f"docs/harness/waiting-time-playbook.md); call wait again", file=sys.stderr)
        return WAIT_MAX_CAP
    return requested


def cmd_wait(args: argparse.Namespace) -> int:
    """`wait <task> [--max S]`: observe the detached job for at most S seconds (default JOB_MAX_DEFAULT, capped at WAIT_MAX_CAP; see docs/harness/waiting-time-playbook.md)."""
    task_dir = _resolve_task_dir(args.task_dir, get_repo_root())
    if not task_dir.is_dir():
        print(f"validation_status: no such task dir: {task_dir}", file=sys.stderr)
        return 1
    _utf8_stdio()
    return _wait_loop(task_dir, _wait_max_s(args.max))


def cmd_detach(args: argparse.Namespace, raw_argv: list[str]) -> int:
    """`run|probe|ra ... --detach [--max S]`: start the worker outside this process tree, then `wait --max S`."""
    if _IN_JOB:
        print("validation_status: --detach inside a detached job is refused", file=sys.stderr)
        return 2
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(args.task_dir, repo_root)
    if not task_dir.is_dir():
        print(f"validation_status: no such task dir: {task_dir}", file=sys.stderr)
        return 1
    _utf8_stdio()
    max_s = _wait_max_s(args.max)

    if _reads_shared_state(args):  # RT-31: a shared-state command never starts beside a live job of any box
        refused = _plain_run_refused(args)
        if refused is not None:
            return refused
    busy = _kult_box_busy(task_dir)  # a live multi-box kult job holds this box
    if busy:
        print(busy, flush=True)
        return 6

    job = _read_job(task_dir)
    if job == {}:
        box_txt, env_txt = _box_args()
        print(f"RUN-ACTIVE {box_txt}job pid=? case=- log=? - unreadable {task_dir / _mk('job')}; use: "
              f"{env_txt}validation_status.py wait {args.task_dir}", flush=True)
        return 6
    if job and job.get("exit_code") is None:
        case = _job_case(task_dir, job)
        if _job_pid_alive(job):
            hb_age = _job_hb_age_s(job)
            if hb_age is not None and hb_age > JOB_HUNG_S:
                print(_job_hung_line(task_dir, job, hb_age), flush=True)
            box_txt, env_txt = _box_args()
            print(f"RUN-ACTIVE {box_txt}job pid={job.get('pid', '?')} case={case} "
                  f"log={task_dir / str(job.get('log') or '')} - use: "
                  f"{env_txt}validation_status.py wait {args.task_dir}", flush=True)
            return 6
        killed = _kill_job_children(task_dir, job)
        print(f"STALE-JOB cleared pid={job.get('pid', '?')} case={case} killed_case={killed}", flush=True)
    elif job is None:
        marker = _marker_info(task_dir)
        if marker is not None and not _marker_pid_alive(marker):
            killed = _kill_job_children(task_dir, None)
            print(f"STALE-JOB cleared pid={marker.get('pid', '?')} case={marker.get('case') or '-'} "
                  f"killed_case={killed}", flush=True)
    _clear_job_state(task_dir)

    (task_dir / RUNS_DIR).mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rel_log = f"{RUNS_DIR}/job-{stamp}.log"
    n = 0
    while (task_dir / rel_log).exists() and n < 100:  # two jobs in one second
        n += 1
        rel_log = f"{RUNS_DIR}/job-{stamp}-{n}.log"
    log_path = task_dir / rel_log
    spawn_argv = [sys.executable, str(Path(__file__).resolve()), "_spawn", str(task_dir),
                  "--log", rel_log, "--", *_detach_argv(raw_argv)]
    # Spawn-time fds (DA-11): no descendant may inherit the caller's pipe, or the Bash tool would not return.
    with open(log_path, "ab") as logf:
        try:
            proc = _detached_popen(spawn_argv, cwd=repo_root, stdin=subprocess.DEVNULL,
                                   stdout=logf, stderr=subprocess.STDOUT, close_fds=True)
        except OSError as exc:
            print(f"JOB-START-FAILED {exc} log={log_path}", flush=True)
            return 10
    try:
        proc.wait(timeout=JOB_START_WAIT_S)  # the intermediate exits as soon as the worker is started
    except subprocess.TimeoutExpired:
        pass
    deadline = time.monotonic() + JOB_START_WAIT_S
    while True:
        started = _read_job(task_dir)
        if started and started.get("log") == rel_log:
            break
        if time.monotonic() >= deadline or proc.poll() not in (None, 0):
            print(f"JOB-START-FAILED no worker appeared log={log_path}", flush=True)
            return 10
        time.sleep(0.1)
    print(f"JOB-STARTED pid={started.get('pid', '?')} log={log_path}", flush=True)
    return _wait_loop(task_dir, max_s)


def _hidden_job_cmd(raw: list[str]) -> int:
    """`_spawn|_job <task> --log <rel> -- <argv>` (internal; parsed by hand so the forwarded argv is untouched)."""
    if len(raw) < 6 or raw[2] != "--log" or raw[4] != "--":
        print(f"usage: {raw[0]} <task> --log <rel> -- run|probe|ra|repo-ult|oracle-run <args>", file=sys.stderr)
        return 2
    fwd = raw[5:]
    if fwd[0] not in ("run", "probe", "ra", "repo-ult", "oracle-run") or "--detach" in fwd:
        print(f"validation_status: {raw[0]} forwards only a non-detached run|probe|ra|repo-ult|oracle-run (got {fwd!r})", file=sys.stderr)
        return 2
    repo_root = get_repo_root()
    task_dir = _resolve_task_dir(raw[1], repo_root)
    if raw[0] == "_spawn":
        return cmd_spawn(task_dir, raw[3], fwd, repo_root)
    return cmd_job(task_dir, raw[3], fwd)


def cmd_spawn(task_dir: Path, rel_log: str, fwd: list[str], repo_root: Path) -> int:
    """Intermediate of the double spawn: starts the worker, then exits at once, so the worker is not a child of the launcher."""
    argv = [sys.executable, str(Path(__file__).resolve()), "_job", str(task_dir), "--log", rel_log, "--", *fwd]
    with open(task_dir / rel_log, "ab") as logf:
        try:
            _detached_popen(argv, cwd=repo_root, stdin=subprocess.DEVNULL,
                            stdout=logf, stderr=subprocess.STDOUT, close_fds=True)
        except OSError as exc:
            print(f"validation_status: worker spawn failed: {exc}", file=sys.stderr)
            return 1
    return 0


def cmd_job(task_dir: Path, rel_log: str, fwd: list[str]) -> int:
    """The worker: runs `main(fwd)` in-process (stdout/stderr already are the job log) and is the SOLE writer of
    the job file (tmp + os.replace under one lock shared with the heartbeat thread). `exit_code` once set is final."""
    global _IN_JOB
    _IN_JOB = True
    _utf8_stdio()
    lock = threading.Lock()
    case = fwd[2] if fwd[0] == "run" and len(fwd) > 2 and not fwd[2].startswith("-") else None
    if fwd[0] == "repo-ult":
        case = "repo-ult"
    job: dict[str, Any] = {
        "pid": os.getpid(), "pid_start": _proc_start(os.getpid()),
        "argv": fwd, "log": rel_log, "started_at": _utc_iso(), "heartbeat_at": _utc_iso(),
        "case": case, "child": None, "exit_code": None, "ended_at": None,
    }
    if fwd[0] == "repo-ult" and not {"--partial", "--show-base", "--at-base"} & set(fwd):
        try:
            import kult_shards
            names, _notes, err = kult_shards.resolve_boxes(
                os.environ.get("LAIATH_KULT_BOXES", "").strip(), gpu_target.boxes(task_dir), os.environ)
        except Exception:
            names, err = [], "error"
        if not err and len(names) >= 2:
            job["kult_boxes"] = list(names)

    def write(**upd: Any) -> None:
        with lock:
            if job["exit_code"] is not None:
                return
            job.update(upd)
            _atomic_json(task_dir / _mk("job"), job)

    write()
    # Case processes inherit this: a headless claude session inside the case (V17) must not have its Stop hook
    # wait on this job, which cannot end before that session does.
    os.environ["LAIATH_VS_JOB"] = f"{job['pid']}:{job['pid_start']}"

    def note_child(pid: int, start: str, phase: str) -> None:
        write(child={"pid": pid, "start": start, "phase": phase} if pid else None)

    def on_signal(signum: int, frame: Any) -> None:
        """TERM/HUP (SIGBREAK on Windows): end the case in flight, drop the marker, record 128+sig, leave at once."""
        code = 128 + int(signum)
        _term_kill_children(job)
        marker = _marker_info(task_dir)
        if marker is not None and marker.get("pid") == os.getpid():
            _unlink_quiet(task_dir / _mk("running"))
        lock.acquire(timeout=3)  # the interrupted main thread may hold it; never block the exit on it
        if job["exit_code"] is None:
            job.update(exit_code=code, ended_at=_utc_iso(), heartbeat_at=_utc_iso())
            _atomic_json(task_dir / _mk("job"), job)
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
        os._exit(code)

    global _CHILD_NOTE
    _CHILD_NOTE = note_child
    for sig_name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, on_signal)
            except (ValueError, OSError):
                pass
    stop = threading.Event()
    try:
        beat_s = float(os.environ.get("LAIATH_VS_HEARTBEAT_S") or JOB_HEARTBEAT_DEFAULT_S)
    except ValueError:
        beat_s = JOB_HEARTBEAT_DEFAULT_S

    def beat() -> None:
        while not stop.wait(max(0.1, beat_s)):
            marker_case = _job_case(task_dir, job)
            if marker_case == "-":
                marker_case = "repo-ult" if fwd[0] == "repo-ult" else None
            write(heartbeat_at=_utc_iso(), case=marker_case)

    threading.Thread(target=beat, daemon=True).start()
    rc = 1
    try:
        rc = main(fwd)
        rc = 0 if rc is None else int(rc)
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:  # noqa: BLE001 - the traceback goes to the job log, the exit code to the job file
        traceback.print_exc()
        rc = 1
    finally:
        stop.set()
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
        write(exit_code=rc, ended_at=_utc_iso(), heartbeat_at=_utc_iso())
    return rc


# =============================================================================
# Main
# =============================================================================

def cmd_repo_ult(args: argparse.Namespace) -> int:
    """`repo-ult <task> [--partial | --show-base]`: delegates to repo_ult.main (the CLI lives there)."""
    fwd = [args.task_dir]
    if args.partial:
        fwd.append("--partial")
    if args.show_base:
        fwd.append("--show-base")
    if getattr(args, "at_base", False):
        fwd.append("--at-base")
    return repo_ult.main(fwd)


def _github_credential_refusal(task_dir) -> str | None:
    for td in (_resolve_task_dir(task_dir, get_repo_root()), Path(task_dir).resolve()):
        line = child_env.refusal_line(td, os.environ)
        if line:
            return line
    return None


def main(argv: list[str] | None = None) -> int:
    # TMPDIR/TEMP/TMP -> the unified run root before any subcommand work, so the children that cannot import laiath_tmp
    # (perf_vs_base.py inlined into an at-base run, regress_parity.py) land their default `tempfile` files there too.
    laiath_tmp.use_for_process()
    raw = list(sys.argv[1:]) if argv is None else list(argv)
    exec_words: list[str] = []
    if raw and raw[0] == "exec" and "--" in raw:  # `exec <task> --tag ... -- <cmd>`: the command is never parsed
        cut = raw.index("--")
        raw, exec_words = raw[:cut], raw[cut + 1:]
    if raw and raw[0] in ("_spawn", "_job"):
        return _hidden_job_cmd(raw)
    if raw and raw[0] == "_leader":
        return _leader_main(raw[1:])
    parser = argparse.ArgumentParser(
        description="S-591 validation-status tracker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    p_stamp = sub.add_parser("stamp", help="Record commit/fingerprint/sources before an execution-agent dispatch")
    p_stamp.add_argument("task_dir")

    p_append = sub.add_parser("append", help="Append one run record to validation-runs.jsonl")
    p_append.add_argument("task_dir")
    p_append.add_argument(
        "record", help="JSON object (or path to a JSON file) with at least 'case' and 'outcome'"
    )

    p_build = sub.add_parser("build", help="Regenerate validation-status.json")
    p_build.add_argument("task_dir")

    p_required = sub.add_parser(
        "required", help="Fail-closed gate check: PRESENT/EXEMPT/MAINT exit 0, MISSING exit 3"
    )
    p_required.add_argument("task_dir")
    p_required.add_argument("--base", help="Base commit/ref (overrides $LAIATH_VALIDATION_BASE)")

    p_base = sub.add_parser(
        "base", help="Print the resolved validation base sha (stdout); source/note on stderr; exit 3 when unresolvable"
    )
    p_base.add_argument("task_dir")
    p_base.add_argument("--base", help="Base commit/ref (overrides $LAIATH_VALIDATION_BASE)")

    for name, text in (
        ("impact", "Read-only IMPACT {json}: cases an uncommitted change must re-run"),
        ("promote", "Move verified working-tree results into validation-status.json (exit 3 = gate not met)"),
    ):
        p_imp = sub.add_parser(name, help=text)
        p_imp.add_argument("task_dir")
        p_imp.add_argument("--target", help="Comma-separated case ids the change must fix")

    p_replay = sub.add_parser("replay", help="Match a case's evidence_required against a recorded output file (no records)")
    p_replay.add_argument("task_dir")
    p_replay.add_argument("case_id")
    p_replay.add_argument("--output", required=True, help="Recorded driver output file")
    p_redteam = sub.add_parser("redteam", help="Split testset-redteam*.md DEMANDs into dispose/checklist; --verify checks dispositions")
    p_redteam.add_argument("task_dir")
    p_redteam.add_argument("--verify", action="store_true", help="List ids not yet dispositioned (exit 3 if any)")
    p_redteam.add_argument("--only", choices=("plan", "check"), help="With --verify: evaluate one side only")

    p_run = sub.add_parser("run", help="Run one case's run.cmd and record the result")
    p_run.add_argument("task_dir")
    p_run.add_argument("case_id", nargs="?")
    p_run.add_argument("--tier", choices=["prep", "tier0", "tier1", "tier2", "all", "smoke", "full"], default=None, help="prep = the one-shot stage before tier0; smoke = tier0, full = all (legacy names)")
    p_run.add_argument("--stale", action="store_true", help="Run impact's to_run list")
    p_run.add_argument("--remaining", action="store_true", help="After the fix commit: run previous FAIL/INCONCLUSIVE cases, then never-run cases; stops at the first FAIL")
    p_run.add_argument("--target", default=None, help="With --stale: comma-separated case ids (as impact --target)")
    p_run.add_argument("--machine", choices=["local", "gpu"], default=None)
    p_run.add_argument("--timeout", type=float, default=None, help="Seconds before the case is killed")
    p_run.add_argument("--at-base", action="store_true",
                       help="Run a new: false gpu case with the base commit synced (record at_base: true)")
    p_run.add_argument("--experiment", default=None,
                       help="With --at-base: <debug-graph path>#<experiment id>; lifts the epic perf-session at-base refusal")
    p_run.add_argument(
        "--force", action="store_true",
        help="Run a case with a config-lint error or past an `after:` gate (never overrides tier0-red)",
    )
    p_run.add_argument("--detach", action="store_true",
                       help="Run in a detached worker, then behave like `wait <task> --max S`")
    p_run.add_argument("--max", type=_nonneg_int, default=None,
                       help=f"With --detach: seconds to observe before returning (default {JOB_MAX_DEFAULT})")

    p_exec = sub.add_parser(
        "exec", help="exec <task> --tag T --cap-min M [--machine local|gpu] -- <cmd>: raw run with the watch and cap capture of `run`; writes no record")
    p_exec.add_argument("task_dir")
    p_exec.add_argument("--tag", required=True, help="Names runs/exp-<tag>-<ts>.log and its -capture dir")
    p_exec.add_argument("--cap-min", type=float, required=True, help="Minutes before the command is killed (one hang capture first)")
    p_exec.add_argument("--machine", choices=["local", "gpu"], default="local",
                        help="gpu = through $LAIATH_GPU_EXEC (refused, exit 6, when unset)")

    p_probe = sub.add_parser("probe", help="Run gpu_env_probe.sh on the GPU box; write <task>/probe.json")
    p_probe.add_argument("task_dir")
    p_probe.add_argument("--detach", action="store_true",
                         help="Run in a detached worker, then behave like `wait <task> --max S`")
    p_probe.add_argument("--max", type=_nonneg_int, default=None,
                         help=f"With --detach: seconds to observe before returning (default {JOB_MAX_DEFAULT})")

    p_ra = sub.add_parser("ra", help="Run the plan.md Runtime-assumption checks; write <task>/ra-results.json")
    p_ra.add_argument("task_dir")
    p_ra.add_argument("--id", default=None, help="Run one row only (RA-<n>)")
    p_ra.add_argument("--box", default=None,
                      help="Run the gpu checks on this recorded secondary box; write only by_box[<its box key>]")
    p_ra.add_argument("--detach", action="store_true",
                      help="Run in a detached worker, then behave like `wait <task> --max S`")
    p_ra.add_argument("--max", type=_nonneg_int, default=None,
                      help=f"With --detach: seconds to observe before returning (default {JOB_MAX_DEFAULT})")

    p_bj = sub.add_parser("box-join", help="Preflight a secondary GPU box (host, sync, stamp) before it takes sweep work")
    p_bj.add_argument("task_dir")
    p_bj.add_argument("--box", required=True, help="Name of a recorded gpu-target box (not primary, not local)")

    p_orun = sub.add_parser(
        "oracle-run", help="Run a model_limit case's oracle.cmd on a FAIL-FINAL case; write <task>/oracle-runs.jsonl")
    p_orun.add_argument("task_dir")
    p_orun.add_argument("case_id")
    p_orun.add_argument("--cap-min", type=float, default=ORACLE_CAP_MIN,
                        help=f"Wall-clock cap of the oracle command in minutes (default {ORACLE_CAP_MIN:g})")
    p_orun.add_argument("--detach", action="store_true",
                        help="Run in a detached worker, then behave like `wait <task> --max S`")
    p_orun.add_argument("--max", type=_nonneg_int, default=None,
                        help=f"With --detach: seconds to observe before returning (default {JOB_MAX_DEFAULT})")
    p_term = sub.add_parser(
        "terminal", help="Recompute and print the terminal state (VALIDATION-FAIL / GATE-CLEAR / NONE); never reads "
                         "validation-status.json")
    p_term.add_argument("task_dir")

    p_wait = sub.add_parser(
        "wait", help="Observe the detached job: stream its log; WAIT-DONE <exit> / WAIT-RUNNING (exit 9) / JOB-LOST (exit 10)")
    p_wait.add_argument("task_dir")
    p_wait.add_argument("--max", type=_nonneg_int, default=None,
                        help=f"Seconds to observe before returning WAIT-RUNNING (default {JOB_MAX_DEFAULT}, capped at {WAIT_MAX_CAP}; see docs/harness/waiting-time-playbook.md)")

    p_mw = sub.add_parser(
        "machine-watch",
        help="Write machine-level CPU / GPU liveness (local + remote GPU target) to a JSON file until --until-pid exits")
    p_mw.add_argument("--out", default=None, help="Output file (default $LAIATH_MACHINE_LIVENESS, else <repo>/.laiath/.machine-liveness.json)")
    p_mw.add_argument("--interval", type=float, default=None, help="Seconds between samples (default $LAIATH_LIVENESS_INTERVAL_S, 30)")
    p_mw.add_argument("--until-pid", type=int, default=None, help="Exit once this pid is gone")

    p_int = sub.add_parser("integrity", help="Testset-integrity / protected-path findings (exit 3 = open)")
    p_int.add_argument("task_dir")
    p_int.add_argument("--accept", action="append", help="Finding key (case:<id> | path:<p> | hook:<hook>:<sha> | model-limit:<id>) to accept (check only)")
    p_int.add_argument("--reason", help="Why (>= 15 chars)")
    p_int.add_argument("--path-unchanged", action="store_true", help="With one driver:<id> --accept of a heavy case: its last PASS stays valid across the driver edit (check only)")
    p_int.add_argument("--twin", help="Default-config twin case id (needed to accept a knob-added case: finding)")
    p_int.add_argument("--oracle-evidence", help="With --accept model-limit:<id>: the log of the latest `oracle-run` of that case (check only)")

    p_lint = sub.add_parser("lint", help="Static-lint validation-testset.yaml (validation_lint.RULES)")
    p_lint.add_argument("task_dir")

    p_summary = sub.add_parser(
        "summary", help="Read-only VALIDATION_SUMMARY {json} line (never writes status/stamp)"
    )
    p_summary.add_argument("task_dir")

    p_repo_ult = sub.add_parser(
        "repo-ult", help="Repo-wide ULT at the gate: in-repo T1 + Kernel ULT stages, record <task>/repo-ult-runs.jsonl")
    p_repo_ult.add_argument("task_dir")
    p_repo_ult.add_argument("--partial", action="store_true", help="Re-run only after a fail at HEAD (partial forms)")
    p_repo_ult.add_argument("--show-base", action="store_true", help="Read-only: print base, changed paths, applicability")
    p_repo_ult.add_argument("--at-base", action="store_true", help="Run the full repo-ult at the merge-base (pr-review baseline)")
    p_repo_ult.add_argument("--detach", action="store_true",
                            help="Run in a detached worker, then behave like `wait <task> --max S`")
    p_repo_ult.add_argument("--max", type=_nonneg_int, default=None,
                            help=f"With --detach: seconds to observe before returning (default {JOB_MAX_DEFAULT})")

    p_skipcheck = sub.add_parser(
        "skipcheck", help="Self-skip check of a run log: SELF-SKIP reason=<line> (exit 3) or NO-SKIP (exit 0); exit 2 unreadable"
    )
    p_skipcheck.add_argument("log")
    p_skipcheck.add_argument("--skip", help="the row's gate.skip regex (re.M)")

    args = parser.parse_args(raw)
    if not args.command:
        parser.print_help()
        return 1
    if args.command == "exec":
        args.cmd = exec_words  # after `--`: one word = shell text, several = joined quoted
    if args.command in ("run", "probe", "ra", "repo-ult", "oracle-run") and args.max is not None and not args.detach:
        print("usage: --max needs --detach", file=sys.stderr)
        return 1

    if args.command in ("run", "exec", "probe", "ra", "oracle-run") or (args.command == "repo-ult" and not args.show_base):
        # pr-review only: refuse before any job/pid exists (covers sweeps and --detach); --show-base is read-only
        refusal = _github_credential_refusal(args.task_dir)
        if refusal:
            print(refusal)
            return 6
    if args.command == "run":
        many = bool(args.tier or args.stale or args.remaining)
        if bool(args.case_id) == many or (args.machine and not many):
            print(
                "usage: run <task> <case_id> | run <task> [--tier tier0|tier1|tier2|all] [--stale] [--machine local|gpu] (--machine needs --tier/--stale)",
                file=sys.stderr,
            )
            return 1
        if args.stale and args.remaining:
            print("usage: --stale and --remaining are separate steps", file=sys.stderr)
            return 1
        if args.target and not args.stale:
            print("usage: --target needs --stale", file=sys.stderr)
            return 1
        if many and args.at_base:
            print("usage: --at-base needs a single case_id", file=sys.stderr)
            return 1
        if args.force and os.environ.get("LAIATH_HEADLESS_GOAL") == "1":
            print("validation_status: --force is user-only and refused in a headless run; report the refusal raw", file=sys.stderr)
            return 6
    if args.command == "repo-ult" and args.show_base and (args.partial or args.detach):
        print("usage: --show-base is read-only and takes no --partial/--detach", file=sys.stderr)
        return 1
    if args.command == "repo-ult" and args.at_base and (args.partial or args.show_base):
        print("usage: --at-base takes no --partial/--show-base", file=sys.stderr)
        return 1
    if (args.command in ("run", "probe", "ra", "oracle-run") or (args.command == "repo-ult" and not args.show_base)) \
            and not args.detach and not _IN_JOB:
        refused = _plain_run_refused(args)
        if refused is not None:
            return refused
    if args.command == "run":
        if args.detach:
            return cmd_detach(args, raw)
        if many:
            return cmd_run_many(args)
    if args.command in ("probe", "ra", "repo-ult", "oracle-run") and args.detach:
        return cmd_detach(args, raw)

    commands = {
        "stamp": cmd_stamp,
        "append": cmd_append,
        "build": cmd_build,
        "required": cmd_required,
        "base": cmd_base,
        "impact": cmd_impact,
        "promote": cmd_promote,
        "replay": cmd_replay,
        "redteam": cmd_redteam,
        "run": cmd_run,
        "exec": cmd_exec,
        "probe": cmd_probe,
        "ra": cmd_ra,
        "box-join": cmd_box_join,
        "oracle-run": cmd_oracle_run,
        "terminal": cmd_terminal,
        "wait": cmd_wait,
        "lint": cmd_lint,
        "integrity": cmd_integrity,
        "summary": cmd_summary,
        "skipcheck": cmd_skipcheck,
        "machine-watch": cmd_machine_watch,
        "repo-ult": cmd_repo_ult,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
