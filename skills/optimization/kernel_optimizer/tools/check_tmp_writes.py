#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Static check: nothing in this repo writes to the system temp directory (SDL).

Rule: temp files live under the repo, never under /tmp, /var/tmp, /dev/shm, %TEMP% / %TMP%, C:\\Windows\\Temp or a
self-made folder such as C:\\tmp_ko. Workflow runs use <RUN_DIR>/tmp (TMP_DIR, also exported as TMPDIR / TEMP / TMP
for compilers and profilers) and <RUN_DIR>/scratch; scripts use the checkout temp root (<LAIATH checkout>/.laiath/tmp/run
inside LAIATH, else <kernel_optimizer checkout>/.tmp/run).

Scans every tracked file (git ls-files) except vendored trees:
  code (.py .sh .bash .ps1 .bat .cmd .js)
    - a path literal under a system temp root: '/tmp', '/var/tmp', '/dev/shm', 'C:\\tmp...', 'C:\\Windows\\Temp'
    - the system temp lookups: %TEMP% / %TMP%, $env:TEMP / $env:TMP, GetTempPath, os.tmpdir(), tempfile.gettempdir()
    - Python tempfile calls without dir= (mkdtemp, mkstemp, NamedTemporaryFile, TemporaryDirectory, ...)
    - shell mktemp without -p / --tmpdir
  text (.md .txt)
    - a shell write (>, tee, -o, cp, mv, mktemp) followed on the same line by a system temp root
Every hit is a fix or an ALLOWLIST entry `<file>::<stripped line, first 80 chars>` -> reason; an entry that matches
nothing (in a file of this layout) fails too. Stdlib only.

Usage: python3 tools/check_tmp_writes.py [--root <repo>] [-v]
Exit: 0 clean, 1 hits or stale allowlist entries.
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys

VENDORED = ("embargo/tools/external-release-gtpin-",)
CODE_EXT = (".py", ".sh", ".bash", ".ps1", ".bat", ".cmd", ".js")
TEXT_EXT = (".md", ".txt")

_ROOT = r"(?:/tmp|/var/tmp|/dev/shm)(?![\w\-])"
_WIN = r"[A-Za-z]:[\\/]+(?:tmp|temp|windows[\\/]+temp)\w*"
CODE_PATTERNS = (
    ("temp-literal", re.compile(r"""['"`]""" + _ROOT)),
    ("temp-literal", re.compile(r"(?<![\w.~$\-/}>)\]])" + _ROOT + r"/", re.I)),
    ("win-temp-dir", re.compile(_WIN, re.I)),
    ("env-temp", re.compile(r"%(?:TEMP|TMP)%|\$env:(?:TEMP|TMP)\b|GetTempPath|os\.tmpdir\(\)|gettempdir\(\)", re.I)),
    ("mktemp-no-dir", re.compile(r"\bmktemp\b(?![^\n]*(?:\s-p\s|--tmpdir|\s-p\"|\s-p'))")),
)
_VERB = r"(?:(?<![-=<>|])>>?|\btee\b|\s-o\s|\bcp\b|\bmv\b|\bmktemp\b)"
TEXT_RE = re.compile(_VERB + r".*(?:(?<![\w.~$\-}>)\]])" + _ROOT + "|" + _WIN + ")", re.I)  # <X>/tmp, ${X}/tmp: not a root
TEMPFILE_FUNCS = {"mkdtemp", "mkstemp", "NamedTemporaryFile", "TemporaryDirectory", "TemporaryFile",
                  "SpooledTemporaryFile", "mktemp"}

# <file>::<stripped line, first 80 chars> -> reason
_PROSE = "data: prose that forbids the system temp dir (the SDL rule itself), not a write"
_REMOTE = "remote: vLLM payload patched into a container on the target box, never run on this host"
ALLOWLIST: dict[str, str] = {
    "tools/check_tmp_writes.py::*": "data: this checker's own patterns and docs",
    "workflow/kernel_optimizer.workflow.js::%TEMP% / %TMP% folders or C:\\\\Windows\\\\Temp) and never create a new folder":
        _PROSE,
    "workflow/kernel_optimizer.workflow.js::outside RUN_DIR (no C:\\\\tmp_ko, C:\\\\tmp, ~/tmp or similar). Tools that make":
        _PROSE,
    "workflow/kernel_optimizer.workflow.js::PowerShell: $env:TMPDIR = $env:TEMP = $env:TMP = \"${TMP_DIR}\";":
        "data: the instruction that points TEMP / TMP at TMP_DIR (sets, not reads, the system temp)",
    "skills/kernel/kernel-developing/kernel_specific_skills/infllmv2-sparse-attention/vllm-integration/assets/infllmv2_esimd_attn.py::torch.save(kv_dump, '/tmp/sparse_kv_dump.pt')":
        _REMOTE,
    "skills/kernel/kernel-developing/kernel_specific_skills/moe-kernels/vllm-integration/assets/minicpm5_moe.py::\"MINICPM5_PROFILE_PATH\", \"/tmp/minicpm5_profile.jsonl\")":
        _REMOTE,
    "embargo/skills/kernel/kernel-developing/kernel_specific_skills/megakernel-decode/assets/case3_exp35b_tp2_fp8/vllm/vllm/models/exp35b/xpu/specialized_decode/peer.py::directory = tempfile.TemporaryDirectory(prefix=\"vllm_exp35b_\")":
        "remote: copy of vLLM PR code (IPC handles of the serving process), runs inside vLLM on the target box",
}


def _key(rel: str, line: str) -> str:
    return f"{rel}::{line.strip()[:80]}"


def _py_tempfile_hits(src: str):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        mod = f.value.id if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else None
        if name in TEMPFILE_FUNCS and (mod in (None, "tempfile")) and not any(k.arg == "dir" for k in n.keywords):
            if mod == "tempfile" or name in ("mkdtemp", "mkstemp", "NamedTemporaryFile", "TemporaryDirectory"):
                out.append((n.lineno, "tempfile-no-dir"))
    return out


def scan_file(rel: str, text: str):
    hits = []
    lines = text.splitlines()
    if rel.endswith(CODE_EXT):
        for i, ln in enumerate(lines, 1):
            for kind, rx in CODE_PATTERNS:
                if rx.search(ln):
                    hits.append((i, kind, ln))
                    break
        if rel.endswith(".py"):
            hits += [(i, k, lines[i - 1]) for i, k in _py_tempfile_hits(text)]
    elif rel.endswith(TEXT_EXT):
        hits += [(i, "text-write", ln) for i, ln in enumerate(lines, 1) if TEXT_RE.search(ln)]
    return hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args(argv)
    files = subprocess.run(["git", "-C", a.root, "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    used, bad = set(), []
    for rel in files:
        if rel.startswith(VENDORED) or not rel.endswith(CODE_EXT + TEXT_EXT):
            continue
        try:
            with open(os.path.join(a.root, rel), encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        for i, kind, ln in scan_file(rel, text):
            k = _key(rel, ln)
            star = f"{rel}::*"
            if k in ALLOWLIST or star in ALLOWLIST:
                used.add(k if k in ALLOWLIST else star)
                continue
            bad.append(f"{rel}:{i}: {kind}: {ln.strip()[:120]}")
    tracked = set(files)   # an entry for a file absent from this layout (e.g. the LAIATH mirror has no embargo/) is not stale
    stale = [k for k in ALLOWLIST if k not in used and k.split("::")[0] in tracked]
    for b in bad:
        print("TMP-WRITE", b)
    for s in stale:
        print("TMP-ALLOWLIST-STALE", s)
    if a.v or not (bad or stale):
        print(f"check_tmp_writes: {len(bad)} hit(s), {len(stale)} stale allowlist entr(y/ies), {len(used)} allowlisted")
    return 1 if bad or stale else 0


if __name__ == "__main__":
    sys.exit(main())
