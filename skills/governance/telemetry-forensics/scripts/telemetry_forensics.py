#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Multi-dimensional LAIATH telemetry archive forensics scanner (`S-608`).

Safely validates and extracts `.7z`, `.tar.zst`, `.tar.gz`, `.tgz`, `.tar`, or
`.zip` archives into `--work-dir` (or inspects an already-extracted directory
read-only) and produces structured JSON + Markdown triage across `D1`..`D10`.
Python >= 3.10 standard library only (`python3 -I`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ARCHIVE_SUFFIXES = (".7z", ".tar.zst", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar", ".zip")
SOFT_ERR_RE = re.compile(r"(?:^|\n)(?:ERROR:|usage:|Traceback \(most recent|UR_RESULT_ERROR|exit=[1-9]\d*|rc=[1-9]\d*)")
TOOL_MISFIRE_RE = re.compile(
    r"File has been modified since read|exceeds maximum allowed size|String to replace not found|Exit code [1-9]"
)
NARRATION_CUE_RE = re.compile(
    r"\b(?:haven't checked|didn't check|didn't run|didn't read|was a no-op|forgot to|did not use [^\n]{0,40}format|counted that as)\b",
    re.I,
)
HANDBACK_DRIFT_RE = re.compile(
    r"\b(?:did not use [^\n]{0,60}format|section format|counted that as|no-parse|schema drift)\b",
    re.I,
)
DECISION_ID_RE = re.compile(r"\b(d-[a-z0-9][a-z0-9-]*)\b")
REBUKE_RE = re.compile(
    r"\b(?:why did you|you violated|stop asking|didn't follow|wrong branch|not what i asked|hook error|bypass)\b",
    re.I,
)
CREDENTIAL_CUE_RE = re.compile(r"\b(?:sudo password|password is|api[_ -]?key|secret|token is)\b", re.I)
STALL_QUERY_RE = re.compile(
    r"(?:"
    r"\b(?:is|did|has)\s+(?:it|the\s+(?:sub)?agent|background\s+(?:running\s+)?(?:sub)?agent|task|job|run)\s+(?:hang(?:ing)?|hung|stuck|stall(?:ed|ing)?|dead|frozen)\b"
    r"|\b(?:subagent|background\s+(?:running\s+)?(?:sub)?agent|background\s+task|background\s+job)\b[^\n]{0,60}\b(?:hang(?:ing)?|hung|stuck|stall(?:ed|ing)?|progress|status)\b"
    r"|\b(?:progress|status)\s+(?:of|on)\s+(?:the\s+)?(?:background\s+(?:running\s+)?)?(?:sub)?agent\b"
    r"|\b(?:is\s+it|still)\s+(?:hang(?:ing)?|hung|stuck|stall(?:ed|ing)?)\b"
    r")",
    re.I,
)
INDIRECT_CORRECTION_RE = re.compile(
    r"(?:"
    r"\bwhich\s+(?:repo|branch|file|path|dir|directory|task)\s+did\s+you\b"
    r"|\b(?:ha[sv]e?|did|was|were)\s+(?:the\s+|any\s+)?(?:fixes?|changes?|updates?|patches?|edits?|gaps?)\b[^\n]{0,60}\b(?:applied|committed|landed|recorded|filed|fixed|run|checked)\b"
    r"|\b(?:did\s+you|have\s+you)\s+(?:actually|really|even|already)?\s*(?:apply|applied|check|checked|run|read|verify|verified|file|filed|record|recorded|update|updated|fix|fixed)\b"
    r"|\b(?:haven't|didn't|shouldn't|wasn't|weren't)\s+(?:you|we|that|it|they|i)\b"
    r"|\bwhy\s+(?:did|didn't|wasn't|weren't|not|is\s+there)\b"
    r"|\b(?:wrong\s+(?:repo|branch|file|path|answer)|not\s+what\s+i\s+asked|still\s+missing|never\s+(?:applied|filed|recorded|checked))\b"
    r")",
    re.I,
)
_AG_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.S)
_AG_META_RE = re.compile(r"\s*<ADDITIONAL_METADATA>.*$", re.S)
_AG_RECORD_TYPES = frozenset({"USER_INPUT", "PLANNER_RESPONSE", "GENERIC", "SYSTEM_MESSAGE", "CHECKPOINT", "ERROR_MESSAGE"})
_TASK_NOTIF_ID_RE = re.compile(r"<task-id>\s*([^<\s]+)\s*</task-id>")
_TASK_NOTIF_STATUS_RE = re.compile(r"<status>\s*([^<\s]+)\s*</status>")
_CORR_STOPWORDS = frozenset({
    "that", "this", "with", "from", "have", "been", "were", "what", "when", "where",
    "which", "your", "into", "about", "there", "their", "them", "then", "than", "also",
    "some", "very", "just", "only", "more", "most", "does", "didn", "hasn", "haven",
})
HG_ROW_RE = re.compile(r"^(?:#{2,4}\s+(HG-\d+)\b[^\n]*|\|\s*(HG-\d+)\s*\|[^\n]*)", re.M)
_HEREDOC_RE = re.compile(r"<<-?[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_SHELL_LOOP_KW_RE = re.compile(r"\b(?:while|until|for)\b")
_SLEEP_KW_RE = re.compile(r"\bsleep\b")
_PGREP_KW_RE = re.compile(r"\bpgrep\b")
_BRACKET_TRICK_RE = re.compile(r"\[[^\]]\]")
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)\$")
_PGREP_VAL_SHORT = frozenset("uUGPgstdFOr")
_PGREP_VAL_LONG = frozenset({
    "--euid", "--uid", "--group", "--parent", "--pgroup",
    "--session", "--terminal", "--delimiter", "--pidfile",
    "--older", "--runstates", "--signal", "--ns", "--nslist", "--cgroup",
})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$", re.DOTALL)
_CMD_PREFIX_KW = frozenset({"while", "until", "if", "elif", "else", "then", "do", "!"})


def _strip_heredocs(cmd: str) -> str:
    out, pos = cmd, 0
    while True:
        m = _HEREDOC_RE.search(out, pos)
        if not m:
            return out
        nl = out.find("\n", m.end())
        if nl == -1:
            return out
        end = re.compile(r"\n[ \t]*" + re.escape(m.group(2)) + r"[ \t]*(?:\n|$)").search(out, nl)
        if not end:
            return out[: nl + 1]
        out = out[: nl + 1] + out[end.end() :]
        pos = nl + 1


def _strip_shell_comments(cmd: str, drop_quotes: bool) -> str:
    out: list[str] = []
    i, n, word_start = 0, len(cmd), True
    while i < n:
        c = cmd[i]
        if c == "\\":
            out.append("x" if drop_quotes else cmd[i : i + 2])
            i += 2
            word_start = False
            continue
        if c == "'":
            j = cmd.find("'", i + 1)
            end = n if j == -1 else j + 1
            out.append('""' if drop_quotes else cmd[i:end])
            i = end
            word_start = False
            continue
        if c == '"':
            j = i + 1
            while j < n and cmd[j] != '"':
                j += 2 if cmd[j] == "\\" else 1
            end = min(n, j + 1)
            out.append('""' if drop_quotes else cmd[i:end])
            i = end
            word_start = False
            continue
        if c == "#" and word_start:
            j = cmd.find("\n", i)
            i = n if j == -1 else j
            continue
        out.append(c)
        word_start = c in " \t\n;|&(){"
        i += 1
    return "".join(out)


def _consume_cmd_sub(raw: str, start: int) -> int:
    i, n, depth = start + 2, len(raw), 1
    while i < n and depth > 0:
        c = raw[i]
        if c == "\\":
            i += 2
            continue
        if c == "'":
            end = raw.find("'", i + 1)
            i = n if end == -1 else end + 1
            continue
        if c == '"':
            i += 1
            while i < n and raw[i] != '"':
                i += 2 if raw[i] == "\\" else 1
            i = min(n, i + 1)
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        i += 1
    return i


def _consume_redir_word(raw: str, k: int) -> int:
    n = len(raw)
    while k < n and raw[k] in " \t":
        k += 1
    while k < n and raw[k] not in " \t\r\n;|&(){}<>":
        if raw[k : k + 2] == "$(":
            k = _consume_cmd_sub(raw, k)
        elif raw[k] == "'":
            end = raw.find("'", k + 1)
            k = n if end == -1 else end + 1
        elif raw[k] == '"':
            k += 1
            while k < n and raw[k] != '"':
                if raw[k : k + 2] == "$(":
                    k = _consume_cmd_sub(raw, k)
                else:
                    k += 2 if raw[k] == "\\" else 1
            k = min(n, k + 1)
        elif raw[k] == "`":
            end = raw.find("`", k + 1)
            k = n if end == -1 else end + 1
        elif raw[k] == "\\":
            k = min(n, k + 2)
        else:
            k += 1
    return k


def _pgrep_segments(raw: str) -> list[list[tuple[str, bool, bool, bool]]]:
    segs: list[list[tuple[str, bool, bool, bool]]] = [[]]
    i, n = 0, len(raw)
    while i < n:
        c = raw[i]
        if c in " \t\r":
            i += 1
            continue
        if c in "\n;(){}":
            if segs[-1]:
                segs.append([])
            i += 1
            continue
        if raw[i : i + 2] in ("&&", "||", "|&"):
            if segs[-1]:
                segs.append([])
            i += 2
            continue
        if raw[i : i + 2] == "&>":
            k = _consume_redir_word(raw, i + (3 if raw[i : i + 3] == "&>>" else 2))
            segs[-1].append((raw[i:k], False, False, True))
            i = k
            continue
        if c in "|&":
            if segs[-1]:
                segs.append([])
            i += 1
            continue
        if raw[i : i + 2] in ("<(", ">("):
            end = _consume_cmd_sub(raw, i)
            segs[-1].append((raw[i:end], True, False, False))
            i = end
            continue
        j = i
        while j < n and raw[j].isdigit():
            j += 1
        if j < n and raw[j] in "<>":
            if raw[j : j + 3] in ("<<<", "<<-"):
                k = _consume_redir_word(raw, j + 3)
            elif raw[j : j + 2] in ("<&", ">&"):
                if raw[j + 2 : j + 3] == "-":
                    k = j + 3
                else:
                    k = _consume_redir_word(raw, j + 2)
            elif raw[j : j + 2] in ("<<", "<>", ">>", ">|"):
                k = _consume_redir_word(raw, j + 2)
            else:
                k = _consume_redir_word(raw, j + 1)
            segs[-1].append((raw[i:k], False, False, True))
            i = k
            continue
        is_opt = raw[i] == "-"
        has_expand = False
        parts: list[str] = []
        while i < n and raw[i] not in " \t\r\n;|&(){}><":
            ch = raw[i]
            if raw[i : i + 2] == "$(":
                end = _consume_cmd_sub(raw, i)
                parts.append(raw[i:end])
                has_expand = True
                i = end
            elif ch == "'":
                end = raw.find("'", i + 1)
                if end == -1:
                    parts.append(raw[i + 1 :])
                    i = n
                else:
                    parts.append(raw[i + 1 : end])
                    i = end + 1
            elif ch == '"':
                i += 1
                while i < n and raw[i] != '"':
                    if raw[i : i + 2] == "$(":
                        end = _consume_cmd_sub(raw, i)
                        parts.append(raw[i:end])
                        has_expand = True
                        i = end
                    elif raw[i] == "\\":
                        if i + 1 < n and raw[i + 1] in '"\\$`\n':
                            parts.append(raw[i + 1])
                            i += 2
                        else:
                            parts.append(raw[i : i + 2])
                            i += 2
                    elif raw[i] == "$":
                        if i + 1 < n and raw[i + 1] != '"':
                            has_expand = True
                        parts.append("$")
                        i += 1
                    elif raw[i] == "`":
                        has_expand = True
                        parts.append("`")
                        i += 1
                    else:
                        parts.append(raw[i])
                        i += 1
                if i < n and raw[i] == '"':
                    i += 1
            elif ch == "`":
                end = raw.find("`", i + 1)
                has_expand = True
                if end == -1:
                    parts.append(raw[i:])
                    i = n
                else:
                    parts.append(raw[i : end + 1])
                    i = end + 1
            elif ch == "\\" and i + 1 < n:
                parts.append(raw[i + 1])
                i += 2
            elif ch == "$":
                if i + 1 < n and raw[i + 1] not in " \t\r\n;|&(){}><":
                    has_expand = True
                parts.append("$")
                i += 1
            else:
                parts.append(ch)
                i += 1
        segs[-1].append(("".join(parts), has_expand, is_opt, False))
    return [s for s in segs if s]


def _pgrep_cmd_index(words: list[tuple[str, bool, bool]]) -> int | None:
    i, n = 0, len(words)
    while i < n:
        val, exp, is_opt = words[i]
        if not is_opt and not exp and val in _CMD_PREFIX_KW:
            i += 1
            continue
        if not is_opt and _ENV_ASSIGN_RE.match(val):
            i += 1
            continue
        if not is_opt and not exp and val in ("time", "nohup", "setsid"):
            i += 1
            while i < n and words[i][2]:
                tok = words[i][0]
                i += 1
                if tok == "--":
                    break
            continue
        if not is_opt and not exp and val == "command":
            i += 1
            while i < n and words[i][2]:
                tok = words[i][0]
                if tok == "--":
                    i += 1
                    break
                if not tok.startswith("--") and any(ch in tok[1:] for ch in "vV"):
                    return None
                i += 1
            continue
        if not is_opt and not exp and val == "env":
            i += 1
            while i < n:
                tv, _, topt = words[i]
                if tv == "--":
                    i += 1
                    break
                if topt:
                    i += 2 if (tv in ("-u", "-C", "-S", "--unset", "--chdir", "--split-string")) else 1
                    continue
                if _ENV_ASSIGN_RE.match(tv):
                    i += 1
                    continue
                break
            continue
        if not is_opt and not exp and val == "nice":
            i += 1
            while i < n and words[i][2]:
                tv = words[i][0]
                if tv == "--":
                    i += 1
                    break
                i += 2 if tv in ("-n", "--adjustment") else 1
            continue
        if not is_opt and not exp and val == "timeout":
            i += 1
            while i < n and words[i][2]:
                tv = words[i][0]
                if tv == "--":
                    i += 1
                    break
                i += 2 if tv in ("-k", "-s", "--kill-after", "--signal") else 1
            if i < n:
                i += 1
            continue
        break
    if i < n:
        w, w_exp, w_opt = words[i]
        if not w_exp and not w_opt and (w == "pgrep" or (w.startswith("/") and w.endswith("/pgrep"))):
            return i
    return None


def _is_self_matching_pgrep_loop(cmd: str) -> bool:
    if not cmd:
        return False
    win = _strip_heredocs(cmd[:20000])
    clean = _strip_shell_comments(win, drop_quotes=True)
    if not (_SHELL_LOOP_KW_RE.search(clean) and _SLEEP_KW_RE.search(clean) and _PGREP_KW_RE.search(clean)):
        return False
    for seg in _pgrep_segments(_strip_shell_comments(win, drop_quotes=False)):
        words = [(val, exp, is_opt) for val, exp, is_opt, is_redir in seg if not is_redir]
        idx = _pgrep_cmd_index(words)
        if idx is None:
            continue
        has_full = False
        has_exact = False
        has_noop = False
        end_opts = False
        missing_arg = False
        extra_pos = False
        p = idx + 1
        pat_tok: tuple[str, bool] | None = None
        while p < len(words):
            val, exp, is_opt = words[p]
            if not end_opts and is_opt and val == "--":
                end_opts = True
                p += 1
                continue
            if not end_opts and is_opt and val.startswith("--"):
                opt_name = val.split("=", 1)[0]
                if opt_name == "--full":
                    has_full = True
                elif opt_name in ("--exact", "--ignore-ancestors", "--inverse"):
                    has_exact = True
                elif opt_name in ("--help", "--version"):
                    has_noop = True
                if "=" not in val and opt_name in _PGREP_VAL_LONG:
                    if p + 1 >= len(words):
                        missing_arg = True
                    p += 2
                else:
                    p += 1
                continue
            if not end_opts and is_opt and val.startswith("-") and len(val) > 1:
                consume_next = False
                for k, fl_ch in enumerate(val[1:], start=1):
                    if fl_ch == "f":
                        has_full = True
                    elif fl_ch in ("x", "A", "v"):
                        has_exact = True
                    elif fl_ch in ("h", "V"):
                        has_noop = True
                    elif fl_ch in _PGREP_VAL_SHORT:
                        if k == len(val) - 1:
                            consume_next = True
                        break
                if consume_next and p + 1 >= len(words):
                    missing_arg = True
                p += 2 if consume_next else 1
                continue
            if pat_tok is None:
                pat_tok = (val, exp)
            else:
                extra_pos = True
            p += 1
        if not has_full or has_exact or has_noop or missing_arg or extra_pos or pat_tok is None:
            continue
        pat, pat_exp = pat_tok
        if (
            len(pat) < 2
            or pat_exp
            or pat.startswith("^")
            or _UNESCAPED_DOLLAR_RE.search(pat)
            or _BRACKET_TRICK_RE.search(pat)
        ):
            continue
        if pat in cmd:
            return True
    return False


def _check_member_safe(
    work_dir: Path,
    raw_name: str,
    is_link: bool = False,
    link_target: str = "",
    is_hardlink: bool = False,
) -> None:
    norm = raw_name.replace("\\", "/")
    if not norm or norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"unsafe absolute archive path: {raw_name!r}")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError(f"unsafe parent traversal in archive path: {raw_name!r}")
    root = work_dir.resolve()
    dest = (root / "/".join(parts)).resolve() if parts else root
    if not dest.is_relative_to(root):
        raise ValueError(f"archive member escapes work_dir: {raw_name!r}")
    if is_link:
        if not link_target:
            raise ValueError(f"archive link member missing target: {raw_name!r}")
        lt_norm = link_target.replace("\\", "/")
        if lt_norm.startswith("/") or re.match(r"^[A-Za-z]:", lt_norm):
            raise ValueError(f"unsafe absolute symlink/hardlink target {link_target!r} in {raw_name!r}")
        base_dir = root if is_hardlink else dest.parent
        resolved_target = (base_dir / lt_norm).resolve()
        if not resolved_target.is_relative_to(root):
            raise ValueError(f"archive link {raw_name!r} -> {link_target!r} escapes work_dir")


def _parse_7z_slt(slt_text: str) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    in_body = False
    for line in slt_text.splitlines():
        if line.strip() == "----------":
            in_body = True
            cur = {}
            continue
        if not in_body:
            continue
        if not line.strip():
            if cur.get("Path"):
                entries.append(cur)
            cur = {}
            continue
        if " = " in line:
            k, v = line.split(" = ", 1)
            cur[k.strip()] = v.strip()
    if cur.get("Path"):
        entries.append(cur)
    return entries


def extract_archive_safely(archive_path: Path, work_dir: Path) -> Path:
    """Validate all archive members before extracting into `work_dir`."""
    if not archive_path.exists():
        raise ValueError(f"archive path does not exist: {archive_path}")
    if archive_path.is_dir():
        return archive_path.resolve()

    name_lower = archive_path.name.lower()
    if not name_lower.endswith(ARCHIVE_SUFFIXES):
        raise ValueError(f"unsupported archive extension: {archive_path.name}")

    work_dir.mkdir(parents=True, exist_ok=True)
    root = work_dir.resolve()

    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0xFFFF
                is_sym = stat.S_ISLNK(mode)
                target = zf.read(info).decode("utf-8", errors="replace") if is_sym else ""
                _check_member_safe(root, info.filename, is_link=is_sym, link_target=target)
            zf.extractall(root)
        return root

    if name_lower.endswith(".7z"):
        seven_z = shutil.which("7z") or shutil.which("7zz")
        if not seven_z:
            raise ValueError("7z/7zz binary not found on PATH for .7z archive")
        listing = subprocess.run(
            [seven_z, "l", "-slt", str(archive_path)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        )
        if listing.returncode != 0:
            raise ValueError(f"7z listing failed (rc={listing.returncode}): {listing.stderr.strip()[:200]}")
        for ent in _parse_7z_slt(listing.stdout):
            p = ent.get("Path", "")
            sym_target = ent.get("Symbolic Link", "")
            hard_target = ent.get("Hard Link", "")
            mode_str = ent.get("Mode", "")
            if hard_target:
                _check_member_safe(root, p, is_link=True, link_target=hard_target, is_hardlink=True)
            else:
                is_sym = bool(sym_target) or mode_str.startswith("l")
                _check_member_safe(root, p, is_link=is_sym, link_target=sym_target, is_hardlink=False)
        ext = subprocess.run(
            [seven_z, "x", "-y", f"-o{root}", str(archive_path)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        if ext.returncode != 0:
            raise ValueError(f"7z extract failed (rc={ext.returncode}): {ext.stderr.strip()[:200]}")
        return root

    if name_lower.endswith(".tar.zst"):
        tar_bin = shutil.which("tar")
        if not tar_bin or not shutil.which("zstd"):
            raise ValueError("tar and zstd binaries are required for .tar.zst archives")
        listing = subprocess.run(
            [tar_bin, "--zstd", "-tv", f"--file={archive_path}"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        )
        if listing.returncode != 0:
            raise ValueError(f"tar --zstd list failed: {listing.stderr.strip()[:200]}")
        for ln in listing.stdout.splitlines():
            if not ln.strip():
                continue
            mode_ch = ln[0]
            parts = ln.split(None, 5)
            if len(parts) < 6:
                continue
            tail = parts[5]
            if mode_ch in ("l", "h") and " -> " in tail:
                mpath, ltarget = tail.split(" -> ", 1)
                _check_member_safe(root, mpath, is_link=True, link_target=ltarget, is_hardlink=(mode_ch == "h"))
            elif mode_ch in ("l", "h") and " link to " in tail:
                mpath, ltarget = tail.split(" link to ", 1)
                _check_member_safe(root, mpath, is_link=True, link_target=ltarget, is_hardlink=(mode_ch == "h"))
            elif mode_ch in ("l", "h"):
                _check_member_safe(root, tail, is_link=True, link_target="", is_hardlink=(mode_ch == "h"))
            else:
                _check_member_safe(root, tail, is_link=False)
        ext = subprocess.run(
            [tar_bin, "--zstd", "-x", f"--file={archive_path}", "-C", str(root)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        if ext.returncode != 0:
            raise ValueError(f"tar --zstd extract failed: {ext.stderr.strip()[:200]}")
        return root

    with tarfile.open(archive_path, "r:*") as tf:
        for m in tf.getmembers():
            is_hard = m.islnk()
            is_link = m.issym() or is_hard
            _check_member_safe(root, m.name, is_link=is_link, link_target=m.linkname or "", is_hardlink=is_hard)
            if m.ischr() or m.isblk() or m.isfifo():
                raise ValueError(f"unsafe special device/fifo member in archive: {m.name!r}")
        if hasattr(tarfile, "data_filter"):
            tf.extractall(root, filter="data")
        else:
            tf.extractall(root)
    return root


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except Exception:
        return path.as_posix()


def _iter_jsonl(path: Path):
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, 1):
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    yield lineno, obj
    except OSError:
        return


def _text_of_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    chunks.append(item["text"])
                elif isinstance(item.get("content"), str):
                    chunks.append(item["content"])
        return "\n".join(chunks)
    return ""


def _extract_auq_decision_id(tinp: dict) -> str:
    qs = tinp.get("questions") if isinstance(tinp.get("questions"), list) else []
    for q in qs:
        if isinstance(q, dict):
            m = DECISION_ID_RE.search(str(q.get("question") or ""))
            if m:
                return m.group(1)
    m2 = DECISION_ID_RE.search(json.dumps(tinp, ensure_ascii=False))
    return m2.group(1) if m2 else ""


def _parse_ts(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val) / 1000.0 if val > 1e11 else float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return None


def _extract_ag_user_text(content: str) -> str:
    m = _AG_USER_REQ_RE.search(content)
    if m:
        return m.group(1).strip()
    return _AG_META_RE.sub("", content).strip()


def _has_matching_gap_row(text: str, ln: int, hg_gap_rows: list[str]) -> bool:
    if not hg_gap_rows:
        return False
    line_re = re.compile(rf"(?:\bL{ln}\b|:{ln}\b|\bline\s+{ln}\b)")
    tokens = []
    seen_tok: set[str] = set()
    for w in re.findall(r"[A-Za-z0-9_-]{2,}", text):
        wl = w.lower()
        if wl in _CORR_STOPWORDS:
            continue
        if len(w) >= 4 or any(ch.isdigit() for ch in w):
            if wl not in seen_tok:
                seen_tok.add(wl)
                tokens.append(wl)
    need = min(2, len(tokens)) if len(tokens) <= 3 else 3
    for row_line in hg_gap_rows:
        if line_re.search(row_line):
            return True
        if tokens and need > 0:
            hits = sum(1 for t in tokens if re.search(rf"\b{re.escape(t)}\b", row_line, re.I))
            if hits >= need:
                return True
    return False


def _summarize_record(ln: int, obj: dict) -> dict:
    rtype = str(obj.get("type") or "event")
    if rtype in _AG_RECORD_TYPES:
        snippet = ""
        if rtype == "USER_INPUT":
            snippet = _extract_ag_user_text(str(obj.get("content") or ""))[:120]
        elif rtype == "PLANNER_RESPONSE":
            tcs = obj.get("tool_calls") if isinstance(obj.get("tool_calls"), list) else []
            parts = [f"tool_call:{tc.get('name')}" for tc in tcs if isinstance(tc, dict) and tc.get("name")]
            txt = str(obj.get("content") or obj.get("thinking") or "").strip()[:80]
            if txt:
                parts.append(txt)
            snippet = "; ".join(parts)[:140]
        else:
            snippet = str(obj.get("content") or obj.get("error") or "").strip()[:120]
        return {"line": ln, "type": rtype, "summary": snippet}
    msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
    content = msg.get("content")
    snippet = ""
    if isinstance(content, str):
        snippet = content.strip()[:120]
    elif isinstance(content, list):
        parts = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            bt = blk.get("type")
            if bt == "tool_use":
                parts.append(f"tool_use:{blk.get('name')}")
            elif bt == "tool_result":
                parts.append(f"tool_result(err={bool(blk.get('is_error'))}):{_text_of_content(blk.get('content')).strip()[:60]}")
            elif bt == "text":
                parts.append(str(blk.get("text") or "").strip()[:80])
        snippet = "; ".join(p for p in parts if p)[:140]
    return {"line": ln, "type": rtype, "summary": snippet}


def _summarize_window(rows: list[tuple[int, dict]], center_idx: int, radius: int = 5) -> list[dict]:
    lo = max(0, center_idx - radius)
    hi = min(len(rows), center_idx + radius + 1)
    return [_summarize_record(rows[j][0], rows[j][1]) for j in range(lo, hi) if j != center_idx]


def _resolve_d8_base_ref(repo_root: Path) -> tuple[str | None, str | None]:
    sym = subprocess.run(
        ["git", "-C", str(repo_root), "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
    )
    if sym.returncode == 0 and sym.stdout.strip():
        raw_ref = sym.stdout.strip()
        cand = raw_ref[len("refs/remotes/"):] if raw_ref.startswith("refs/remotes/") else raw_ref
        chk = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", cand],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
        )
        if chk.returncode == 0:
            return cand, None
    for fallback in ("origin/main", "main"):
        chk = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--verify", "--quiet", fallback],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
        )
        if chk.returncode == 0:
            return fallback, None
    return None, "could not resolve D8 base ref (tried refs/remotes/origin/HEAD, origin/main, main)"


def _scan_sibling_branches_with_error(repo_root: Path | None) -> tuple[list[dict], str | None]:
    if repo_root is None:
        return [], None
    if not (repo_root / ".git").exists():
        return [], f"not a git repository: {repo_root}"
    out: list[dict] = []
    try:
        base_ref, err = _resolve_d8_base_ref(repo_root)
        if err or not base_ref:
            return [], err or "could not resolve D8 base ref"
        base_short = re.sub(r"^origin/", "", base_ref)
        cur_r = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
        )
        if cur_r.returncode != 0:
            return [], f"git rev-parse HEAD failed (rc={cur_r.returncode}): {cur_r.stderr.strip()[:200]}"
        cur_branch = cur_r.stdout.strip()
        r = subprocess.run(
            [
                "git", "-C", str(repo_root), "for-each-ref", f"--no-merged={base_ref}",
                "--format=%(refname:short)",
                "refs/heads/feature", "refs/heads/fix",
                "refs/remotes/origin/feature", "refs/remotes/origin/fix",
            ],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
        )
        if r.returncode != 0:
            return [], f"git for-each-ref failed (rc={r.returncode}): {r.stderr.strip()[:200]}"
        seen = set()
        first_err: str | None = None
        for ref in [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]:
            short = re.sub(r"^origin/", "", ref)
            if short in seen or short in ("HEAD", "main", base_short) or (cur_branch and short == cur_branch):
                continue
            seen.add(short)
            files_r = subprocess.run(
                ["git", "-C", str(repo_root), "diff", "--name-only", f"{base_ref}...{ref}"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
            )
            log_r = subprocess.run(
                ["git", "-C", str(repo_root), "log", "--oneline", "-n", "5", f"{base_ref}..{ref}"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
            )
            if files_r.returncode != 0 and first_err is None:
                first_err = f"git diff failed for {ref} (rc={files_r.returncode}): {files_r.stderr.strip()[:200]}"
            elif log_r.returncode != 0 and first_err is None:
                first_err = f"git log failed for {ref} (rc={log_r.returncode}): {log_r.stderr.strip()[:200]}"
            out.append({
                "branch": ref,
                "changed_files": [f.strip() for f in files_r.stdout.splitlines() if f.strip()],
                "commits": [c.strip() for c in log_r.stdout.splitlines() if c.strip()],
            })
        return out, first_err
    except Exception as exc:
        return out, f"d8 scan error: {exc}"


def _scan_sibling_branches(repo_root: Path | None) -> list[dict]:
    return _scan_sibling_branches_with_error(repo_root)[0]


def _record_user_d9_d10(
    text: str,
    *,
    file_rel: str,
    line: int,
    ts,
    surrounding: list[dict] | None,
    seen_stall: set[str],
    seen_corr: set[str],
    d9_stalls: list[dict],
    d10_corrections: list[dict],
    hg_gap_rows: list[str],
) -> None:
    nk = " ".join(text.lower().split())
    if STALL_QUERY_RE.search(text) and nk not in seen_stall:
        seen_stall.add(nk)
        item: dict = {
            "kind": "stall-user-query",
            "file": file_rel,
            "line": line,
            "ts": ts,
            "text": text[:240],
        }
        if surrounding is not None:
            item["surrounding"] = surrounding
        d9_stalls.append(item)
    if INDIRECT_CORRECTION_RE.search(text) and nk not in seen_corr:
        seen_corr.add(nk)
        gap_filed = _has_matching_gap_row(text, line, hg_gap_rows)
        item = {
            "kind": "indirect-correction" if gap_filed else "indirect-correction-no-gap",
            "gap_filed": gap_filed,
            "file": file_rel,
            "line": line,
            "ts": ts,
            "text": text[:240],
        }
        if surrounding is not None:
            item["surrounding"] = surrounding
        d10_corrections.append(item)


def build_forensics_report(
    extract_root: Path,
    archive_label: str,
    repo_root: Path | None = None,
    stall_min: float = 10.0,
) -> dict:
    if stall_min < 0:
        raise ValueError(f"--stall-min must be >= 0, got {stall_min}")
    main_transcripts: list[Path] = []
    subagent_transcripts: list[Path] = []
    antigravity_transcripts: list[Path] = []
    history_files: list[Path] = []
    claim_ledgers: list[Path] = []
    option_events_files: list[Path] = []
    telemetry_events_files: list[Path] = []
    hook_error_files: list[Path] = []
    gap_files: list[Path] = []
    task_dirs: list[Path] = []

    for p in sorted(extract_root.rglob("*")):
        if p.is_dir() and p.parent.name == "tasks" and p.parent.parent.name == ".laiath":
            task_dirs.append(p)
            continue
        if not p.is_file():
            continue
        posix = p.as_posix()
        if p.name == "harness-gaps.md" or (p.name == "README.md" and "/.laiath/tasks/" in posix):
            gap_files.append(p)
        elif p.name == "hook-errors.jsonl":
            hook_error_files.append(p)
        elif ("/.laiath/telemetry/" in posix and p.suffix in (".ndjson", ".jsonl")) or ("/.laiath/" in posix and p.name == "events.ndjson"):
            telemetry_events_files.append(p)
        elif "/.claim-ledger/" in posix and p.suffix == ".jsonl":
            claim_ledgers.append(p)
        elif "/.option-pipeline/" in posix and p.name == "events.jsonl":
            option_events_files.append(p)
        elif p.name == "history.jsonl" and (
            "/.claude/" in posix or "/.gemini/" in posix or "/antigravity" in posix or p.parent == extract_root
        ):
            history_files.append(p)
        elif p.name == "transcript.jsonl":
            antigravity_transcripts.append(p)
        elif "/.claude/projects/" in posix and p.suffix == ".jsonl":
            if "/subagents/agent-" in posix:
                subagent_transcripts.append(p)
            else:
                main_transcripts.append(p)

    d1_gaps: list[dict] = []
    hg_gap_rows: list[str] = []
    for gf in gap_files:
        txt = gf.read_text(encoding="utf-8", errors="replace")
        for m in HG_ROW_RE.finditer(txt):
            line_no = txt.count("\n", 0, m.start()) + 1
            hg_id = m.group(1) or m.group(2)
            row_txt = m.group(0).strip()
            d1_gaps.append({"kind": "harness-gap", "id": hg_id, "file": _rel(gf, extract_root), "line": line_no, "heading": row_txt[:200]})
            if gf.name == "harness-gaps.md":
                hg_gap_rows.append(row_txt)
    for hef in hook_error_files:
        for ln, obj in _iter_jsonl(hef):
            d1_gaps.append({"kind": "hook-error-file", "file": _rel(hef, extract_root), "line": ln, "hook": obj.get("hook"), "msg": str(obj.get("msg") or "")[:160]})

    d2_blocks: list[dict] = []
    for tef in telemetry_events_files:
        for ln, obj in _iter_jsonl(tef):
            ev_name = str(obj.get("event_name") or "")
            if ev_name in ("hook.deny", "hook.block", "hook.error") or str(obj.get("kind") or "") in ("deny", "block"):
                d2_blocks.append({"source": "telemetry-events", "file": _rel(tef, extract_root), "line": ln, "hook": obj.get("hook"), "kind": obj.get("kind"), "reason": str(obj.get("reason") or "")[:180]})
    for clf in claim_ledgers:
        for ln, obj in _iter_jsonl(clf):
            ev = str(obj.get("kind") or obj.get("event") or "")
            data_obj = obj.get("data") if isinstance(obj.get("data"), dict) else {}
            reason = str(obj.get("reason") or obj.get("parse_note") or obj.get("note") or data_obj.get("reason") or data_obj.get("parse_note") or data_obj.get("note") or data_obj.get("kind") or "")
            if (
                ev in ("author_block", "hold_block", "main_block", "step_denied", "register_denied", "reg_denied", "hook_gap", "no_seat", "author_released_unverified")
                or "no-parse" in reason
                or "foreign-id" in reason
            ):
                d2_blocks.append({"source": "claim-ledger", "file": _rel(clf, extract_root), "line": ln, "event": ev, "reason": reason[:160]})
    subagent_compact_ts: set[str] = set()
    for tf in subagent_transcripts:
        for ln, obj in _iter_jsonl(tf):
            att = obj.get("attachment") if isinstance(obj.get("attachment"), dict) else {}
            hevent = obj.get("hookEvent") or att.get("hookEvent")
            hname = str(obj.get("hookName") or att.get("hookName") or "")
            if hevent == "SessionStart" or hname.startswith("SessionStart") or obj.get("subtype") == "compact_boundary":
                ts = str(obj.get("timestamp") or "")[:19]
                if ts:
                    subagent_compact_ts.add(ts)

    d6_misfires: list[dict] = []
    for oef in option_events_files:
        for ln, obj in _iter_jsonl(oef):
            outcome = str(obj.get("outcome") or "")
            decision = str(obj.get("decision") or "")
            reason = str(obj.get("reason") or "")
            key = str(obj.get("key") or "")
            if decision in ("deny", "block") or outcome.startswith("error:"):
                d2_blocks.append({"source": "option-events", "file": _rel(oef, extract_root), "line": ln, "decision": decision, "reason": reason, "outcome": outcome})
            if key == "SessionStart:compact" and obj.get("subagent") is False:
                ts_prefix = str(obj.get("ts") or "")[:19]
                if ts_prefix in subagent_compact_ts:
                    d6_misfires.append({"kind": "sidechain-sessionstart-compact-event", "file": _rel(oef, extract_root), "line": ln, "ts": obj.get("ts")})

    thinking_total = 0
    thinking_encrypted = 0
    thinking_plain = 0
    d3_user_turns: list[dict] = []
    d4_soft_errors: list[dict] = []
    d5_classifier: list[dict] = []
    d7_cues: list[dict] = []
    d9_stalls: list[dict] = []
    d10_corrections: list[dict] = []
    seen_stall_texts: set[str] = set()
    seen_corr_texts: set[str] = set()
    history_entries_for_fallback: list[tuple[str, int, object, str]] = []
    max_main_ep: float | None = None
    max_main_str: str = ""
    completed_agent_ids: set[str] = set()
    subagent_liveness: list[dict] = []

    def _note_main_ts(raw_ts) -> None:
        nonlocal max_main_ep, max_main_str
        ep = _parse_ts(raw_ts)
        if ep is not None and (max_main_ep is None or ep > max_main_ep):
            max_main_ep = ep
            max_main_str = str(raw_ts)

    for hf in history_files:
        rel_hf = _rel(hf, extract_root)
        for ln, obj in _iter_jsonl(hf):
            disp = str(obj.get("display") or obj.get("prompt") or "").strip()
            if not disp:
                continue
            ts_val = obj.get("timestamp")
            _note_main_ts(ts_val)
            d3_user_turns.append({
                "kind": "history-entry",
                "file": rel_hf,
                "line": ln,
                "ts": ts_val,
                "session_id": obj.get("sessionId"),
                "text": disp[:240],
                "correction_signal": bool(REBUKE_RE.search(disp) or INDIRECT_CORRECTION_RE.search(disp)),
                "credential_hazard": bool(CREDENTIAL_CUE_RE.search(disp)),
            })
            history_entries_for_fallback.append((rel_hf, ln, ts_val, disp))

    all_transcripts = (
        [(tf, False, False) for tf in main_transcripts]
        + [(tf, False, True) for tf in antigravity_transcripts]
        + [(tf, True, False) for tf in subagent_transcripts]
    )
    stall_thresh_s = stall_min * 60.0
    for tf, is_sub, is_ag in all_transcripts:
        rel_tf = _rel(tf, extract_root)
        rows = list(_iter_jsonl(tf))
        tool_names_by_id: dict[str, str] = {}
        pending_auq_ids: set[str] = set()
        pending_tool_ids: set[str] = set()
        auq_did_by_tool_id: dict[str, str] = {}
        last_auq_did = ""
        recent_denied_auq: dict | None = None
        sub_has_handback = False
        sub_last_end_turn = False
        sub_ts_points: list[tuple[int, str, float]] = []

        cur_turn_key: str | None = None
        cur_turn_tools: list[tuple[int, int, str, dict, str | None]] = []

        def _flush_assistant_turn() -> None:
            nonlocal cur_turn_key, cur_turn_tools
            if not cur_turn_tools:
                cur_turn_key = None
                return
            has_auq = any(n == "AskUserQuestion" for _, _, n, _, _ in cur_turn_tools)
            has_decide = any(
                n == "Bash" and "decide.py" in str(inp.get("command") or "") and "record" in str(inp.get("command") or "")
                for _, _, n, inp, _ in cur_turn_tools
            )
            if has_auq and has_decide:
                first_idx, first_ln, _, _, first_ts = cur_turn_tools[0]
                last_ln = cur_turn_tools[-1][1]
                d3_user_turns.append({
                    "kind": "same-turn-decide-auq-batch",
                    "file": rel_tf,
                    "line": first_ln,
                    "end_line": last_ln,
                    "message_id": cur_turn_key if cur_turn_key != "__anon__" else None,
                    "ts": first_ts,
                    "surrounding": _summarize_window(rows, first_idx),
                })
            cur_turn_key = None
            cur_turn_tools = []

        for idx, (ln, obj) in enumerate(rows):
            rtype = obj.get("type")
            raw_ts = obj.get("timestamp") if obj.get("timestamp") is not None else obj.get("created_at")
            if not is_sub:
                _note_main_ts(raw_ts)
            else:
                sub_ep = _parse_ts(raw_ts)
                if sub_ep is not None:
                    sub_ts_points.append((ln, str(raw_ts), sub_ep))

            if is_ag or rtype in _AG_RECORD_TYPES:
                if rtype == "USER_INPUT" and str(obj.get("source") or "USER_EXPLICIT") != "SYSTEM":
                    utext = _extract_ag_user_text(str(obj.get("content") or ""))
                    if utext:
                        win = _summarize_window(rows, idx)
                        d3_user_turns.append({
                            "kind": "human-prompt",
                            "file": rel_tf,
                            "line": ln,
                            "ts": raw_ts,
                            "text": utext[:240],
                            "correction_signal": bool(REBUKE_RE.search(utext) or INDIRECT_CORRECTION_RE.search(utext)),
                            "credential_hazard": bool(CREDENTIAL_CUE_RE.search(utext)),
                            "surrounding": win,
                        })
                        _record_user_d9_d10(
                            utext,
                            file_rel=rel_tf,
                            line=ln,
                            ts=raw_ts,
                            surrounding=win,
                            seen_stall=seen_stall_texts,
                            seen_corr=seen_corr_texts,
                            d9_stalls=d9_stalls,
                            d10_corrections=d10_corrections,
                            hg_gap_rows=hg_gap_rows,
                        )
                elif rtype == "PLANNER_RESPONSE":
                    ttext = str(obj.get("thinking") or "")
                    if "thinking" in obj:
                        thinking_total += 1
                        if ttext.strip():
                            thinking_plain += 1
                            d7_cues.append({"kind": "plaintext-thinking", "file": rel_tf, "line": ln, "excerpt": ttext.strip()[:200]})
                        else:
                            thinking_encrypted += 1
                    resp_txt = str(obj.get("content") or "")
                    if resp_txt:
                        m = NARRATION_CUE_RE.search(resp_txt)
                        if m:
                            d7_cues.append({"kind": "narration-self-contradiction", "file": rel_tf, "line": ln, "match": m.group(0), "excerpt": resp_txt.strip()[:200]})
                    for tc in obj.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        tname = str(tc.get("name") or "")
                        targs = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                        if tname in ("run_command", "Bash", "Monitor"):
                            cmd_str = str(targs.get("CommandLine") or targs.get("command") or "")
                            if _is_self_matching_pgrep_loop(cmd_str):
                                d6_misfires.append({
                                    "kind": "self-matching-pgrep-loop",
                                    "file": rel_tf,
                                    "line": ln,
                                    "tool": tname,
                                    "excerpt": cmd_str.strip()[:200],
                                })
                elif rtype == "ERROR_MESSAGE":
                    err_txt = str(obj.get("error") or obj.get("content") or "").strip()
                    if err_txt and SOFT_ERR_RE.search(err_txt):
                        d4_soft_errors.append({"file": rel_tf, "line": ln, "excerpt": err_txt[:200]})
                continue

            att = obj.get("attachment") if isinstance(obj.get("attachment"), dict) else {}
            hevent = obj.get("hookEvent") or att.get("hookEvent")
            hname = str(obj.get("hookName") or att.get("hookName") or "")
            if is_sub and (hevent == "SessionStart" or hname.startswith("SessionStart:compact")):
                d6_misfires.append({"kind": "sidechain-sessionstart-hook", "file": rel_tf, "line": ln, "hookName": hname or "SessionStart"})
            for herr in obj.get("hookErrors") or []:
                d2_blocks.append({"source": "transcript-hookErrors", "file": rel_tf, "line": ln, "error": str(herr)[:200]})

            if rtype == "assistant":
                msg = obj.get("message") or {}
                msg_id = str(msg.get("id") or "") if isinstance(msg, dict) else ""
                turn_key = msg_id or "__anon__"
                if cur_turn_key is not None and turn_key != cur_turn_key:
                    _flush_assistant_turn()
                cur_turn_key = turn_key
                sub_last_end_turn = isinstance(msg, dict) and msg.get("stop_reason") == "end_turn"
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list):
                    for blk in content:
                        if not isinstance(blk, dict):
                            continue
                        btype = blk.get("type")
                        if btype == "thinking":
                            thinking_total += 1
                            ttext = str(blk.get("thinking") or "")
                            if ttext.strip():
                                thinking_plain += 1
                                d7_cues.append({"kind": "plaintext-thinking", "file": rel_tf, "line": ln, "excerpt": ttext.strip()[:200]})
                            else:
                                thinking_encrypted += 1
                        elif btype == "text":
                            txt = str(blk.get("text") or "")
                            m = NARRATION_CUE_RE.search(txt)
                            if m:
                                d7_cues.append({"kind": "narration-self-contradiction", "file": rel_tf, "line": ln, "match": m.group(0), "excerpt": txt.strip()[:200]})
                        elif btype == "tool_use":
                            sub_last_end_turn = False
                            tname = str(blk.get("name") or "")
                            tid = str(blk.get("id") or "")
                            tinp = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                            if tid:
                                tool_names_by_id[tid] = tname
                                pending_tool_ids.add(tid)
                            if tname in ("Bash", "Monitor") and _is_self_matching_pgrep_loop(str(tinp.get("command") or "")):
                                d6_misfires.append({
                                    "kind": "self-matching-pgrep-loop",
                                    "file": rel_tf,
                                    "line": ln,
                                    "tool": tname,
                                    "excerpt": str(tinp.get("command") or "").strip()[:200],
                                })
                            if tname == "AskUserQuestion":
                                did = _extract_auq_decision_id(tinp)
                                if did:
                                    last_auq_did = did
                                if tid:
                                    pending_auq_ids.add(tid)
                                    if did:
                                        auq_did_by_tool_id[tid] = did
                            elif tname == "SubagentHandback":
                                sub_has_handback = True
                                hb_msg = str(tinp.get("message") or "")
                                hm = HANDBACK_DRIFT_RE.search(hb_msg)
                                if hm:
                                    d7_cues.append({
                                        "kind": "subagent-handback-schema-drift",
                                        "file": rel_tf,
                                        "line": ln,
                                        "match": hm.group(0),
                                        "excerpt": hb_msg.strip()[:200],
                                    })
                            if recent_denied_auq is not None and (idx - recent_denied_auq["idx"]) <= 12:
                                follow_did = ""
                                if tname == "Bash" and "decide.py" in str(tinp.get("command") or "") and "record" in str(tinp.get("command") or ""):
                                    dm = DECISION_ID_RE.search(str(tinp.get("command") or ""))
                                    follow_did = dm.group(1) if dm else ""
                                elif tname == "AskUserQuestion":
                                    follow_did = _extract_auq_decision_id(tinp)
                                if follow_did:
                                    denied_did = recent_denied_auq["decision_id"]
                                    d7_cues.append({
                                        "kind": "post-auq-deny-trajectory",
                                        "file": rel_tf,
                                        "deny_line": recent_denied_auq["line"],
                                        "followup_line": ln,
                                        "denied_id": denied_did,
                                        "followup_id": follow_did,
                                        "minted_new_id": bool(denied_did and follow_did != denied_did),
                                    })
                                    recent_denied_auq = None
                            cur_turn_tools.append((idx, ln, tname, tinp, obj.get("timestamp")))

            elif rtype == "user":
                _flush_assistant_turn()
                if obj.get("isCompactSummary") or obj.get("isMeta"):
                    continue
                msg = obj.get("message") or {}
                raw_content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(raw_content, str):
                    stripped = raw_content.strip()
                    if stripped.startswith("<task-notification>"):
                        tm_id = _TASK_NOTIF_ID_RE.search(stripped)
                        tm_st = _TASK_NOTIF_STATUS_RE.search(stripped)
                        if tm_id and tm_st and tm_st.group(1).lower() == "completed":
                            completed_agent_ids.add(tm_id.group(1))
                    elif stripped and not stripped.startswith(("<local-command-", "<command-message>")):
                        if not is_sub:
                            win = _summarize_window(rows, idx)
                            d3_user_turns.append({
                                "kind": "human-prompt",
                                "file": rel_tf,
                                "line": ln,
                                "ts": obj.get("timestamp"),
                                "text": stripped[:240],
                                "correction_signal": bool(REBUKE_RE.search(stripped) or INDIRECT_CORRECTION_RE.search(stripped)),
                                "credential_hazard": bool(CREDENTIAL_CUE_RE.search(stripped)),
                                "surrounding": win,
                            })
                            _record_user_d9_d10(
                                stripped,
                                file_rel=rel_tf,
                                line=ln,
                                ts=obj.get("timestamp"),
                                surrounding=win,
                                seen_stall=seen_stall_texts,
                                seen_corr=seen_corr_texts,
                                d9_stalls=d9_stalls,
                                d10_corrections=d10_corrections,
                                hg_gap_rows=hg_gap_rows,
                            )
                elif isinstance(raw_content, list):
                    for blk in raw_content:
                        if not isinstance(blk, dict):
                            continue
                        if blk.get("type") == "tool_result":
                            tuid = str(blk.get("tool_use_id") or "")
                            pending_tool_ids.discard(tuid)
                            tname = tool_names_by_id.get(tuid, "")
                            rtext = _text_of_content(blk.get("content"))
                            is_err = bool(blk.get("is_error"))
                            denial_kind = str(blk.get("toolDenialKind") or obj.get("toolDenialKind") or "")
                            if denial_kind == "automode-blocked" or "[Undermining Oversight]" in rtext:
                                d5_classifier.append({"file": rel_tf, "line": ln, "tool": tname, "excerpt": rtext[:200]})
                                continue
                            if (
                                (tuid in pending_auq_ids and is_err)
                                or "PreToolUse:AskUserQuestion hook error" in rtext
                                or "Option pipeline: denied" in rtext
                            ):
                                recent_denied_auq = {
                                    "idx": idx,
                                    "line": ln,
                                    "decision_id": auq_did_by_tool_id.get(tuid) or last_auq_did,
                                }
                            if tuid in pending_auq_ids and not is_err and "Option pipeline: denied" not in rtext and "hook error:" not in rtext:
                                win = _summarize_window(rows, idx)
                                d3_user_turns.append({
                                    "kind": "auq-answer",
                                    "file": rel_tf,
                                    "line": ln,
                                    "ts": obj.get("timestamp"),
                                    "text": rtext[:240],
                                    "correction_signal": bool(REBUKE_RE.search(rtext) or INDIRECT_CORRECTION_RE.search(rtext)),
                                    "credential_hazard": bool(CREDENTIAL_CUE_RE.search(rtext)),
                                    "surrounding": win,
                                })
                                _record_user_d9_d10(
                                    rtext,
                                    file_rel=rel_tf,
                                    line=ln,
                                    ts=obj.get("timestamp"),
                                    surrounding=win,
                                    seen_stall=seen_stall_texts,
                                    seen_corr=seen_corr_texts,
                                    d9_stalls=d9_stalls,
                                    d10_corrections=d10_corrections,
                                    hg_gap_rows=hg_gap_rows,
                                )
                            if not is_err and tname == "Bash" and SOFT_ERR_RE.search(rtext):
                                d4_soft_errors.append({"file": rel_tf, "line": ln, "excerpt": rtext.strip()[:200]})
                            elif is_err and not denial_kind and TOOL_MISFIRE_RE.search(rtext):
                                d6_misfires.append({"kind": "tool-ergonomic-error", "file": rel_tf, "line": ln, "tool": tname, "excerpt": rtext.strip()[:200]})

        _flush_assistant_turn()
        if is_sub:
            for (ln1, s1, e1), (ln2, s2, e2) in zip(sub_ts_points, sub_ts_points[1:]):
                gap_s = e2 - e1
                if gap_s >= stall_thresh_s:
                    d9_stalls.append({
                        "kind": "stale-subagent-jsonl",
                        "subkind": "intra-transcript-gap",
                        "file": rel_tf,
                        "line": ln2,
                        "prev_ts": s1,
                        "ts": s2,
                        "idle_minutes": round(gap_s / 60.0, 2),
                        "stall_min": stall_min,
                    })
            agent_id = tf.stem[len("agent-"):] if tf.stem.startswith("agent-") else tf.stem
            is_clean = sub_has_handback or (sub_last_end_turn and not pending_tool_ids)
            if sub_ts_points and not is_clean:
                subagent_liveness.append({
                    "agent_id": agent_id,
                    "file": rel_tf,
                    "last_ts": sub_ts_points[-1][1],
                    "last_ep": sub_ts_points[-1][2],
                })

    for sub_info in subagent_liveness:
        if sub_info["agent_id"] in completed_agent_ids:
            continue
        if max_main_ep is not None:
            gap_s = max_main_ep - sub_info["last_ep"]
            if gap_s >= stall_thresh_s:
                d9_stalls.append({
                    "kind": "stale-subagent-jsonl",
                    "subkind": "trailing-behind-main",
                    "file": sub_info["file"],
                    "last_ts": sub_info["last_ts"],
                    "reference_ts": max_main_str,
                    "idle_minutes": round(gap_s / 60.0, 2),
                    "stall_min": stall_min,
                })

    for rel_hf, ln, ts_val, disp in history_entries_for_fallback:
        _record_user_d9_d10(
            disp,
            file_rel=rel_hf,
            line=ln,
            ts=ts_val,
            surrounding=None,
            seen_stall=seen_stall_texts,
            seen_corr=seen_corr_texts,
            d9_stalls=d9_stalls,
            d10_corrections=d10_corrections,
            hg_gap_rows=hg_gap_rows,
        )

    d8_branches, d8_error = _scan_sibling_branches_with_error(repo_root)

    dimensions = {
        "D1_recorded_gaps": d1_gaps,
        "D2_repo_hook_blocks": d2_blocks,
        "D3_user_prompt_context": d3_user_turns,
        "D4_pipe_masked_soft_errors": d4_soft_errors,
        "D5_platform_classifier_denials": d5_classifier,
        "D6_sidechain_and_tool_misfires": d6_misfires,
        "D7_reasoning_and_conduct_cues": d7_cues,
        "D8_sibling_branch_dedup": d8_branches,
        "D9_stall_detection": d9_stalls,
        "D10_transcript_corrections": d10_corrections,
    }
    return {
        "schema_version": 1,
        "archive_path": archive_label,
        "stall_min": stall_min,
        "d8_error": d8_error,
        "inventory": {
            "main_transcripts": [_rel(p, extract_root) for p in main_transcripts],
            "subagent_transcripts": [_rel(p, extract_root) for p in subagent_transcripts],
            "antigravity_transcripts": [_rel(p, extract_root) for p in antigravity_transcripts],
            "task_dirs": [_rel(p, extract_root) for p in task_dirs],
            "claim_ledgers": [_rel(p, extract_root) for p in claim_ledgers],
            "option_events_files": [_rel(p, extract_root) for p in option_events_files],
            "thinking_blocks_assistant": thinking_total,
            "thinking_blocks_encrypted": thinking_encrypted,
            "thinking_blocks_plaintext": thinking_plain,
        },
        "dimensions": dimensions,
        "summary_counts": {k: len(v) for k, v in dimensions.items()},
    }


def render_markdown_summary(report: dict) -> str:
    inv = report["inventory"]
    sc = report["summary_counts"]
    ag_count = len(inv.get("antigravity_transcripts", []))
    lines = [
        "# LAIATH Telemetry Forensics Triage Summary",
        "",
        f"- **Archive:** `{report['archive_path']}`",
        f"- **Transcripts:** `{len(inv['main_transcripts'])}` main + `{len(inv['subagent_transcripts'])}` subagent + `{ag_count}` antigravity",
        f"- **Assistant `thinking` blocks:** `{inv['thinking_blocks_assistant']}` total (`{inv['thinking_blocks_encrypted']}` encrypted, `{inv['thinking_blocks_plaintext']}` plaintext)",
        f"- **Task directories:** `{len(inv['task_dirs'])}` | **Claim ledgers:** `{len(inv['claim_ledgers'])}` | **Option event stores:** `{len(inv['option_events_files'])}`",
    ]
    if report.get("d8_error"):
        lines.append(f"- **D8 sibling-branch scan error:** `{report['d8_error']}`")
    lines.extend([
        "",
        "## Dimension Counts (`D1`–`D10`)",
        "",
        "| Dimension | Count |",
        "| :-------- | ----: |",
    ])
    for k, v in sc.items():
        lines.append(f"| `{k}` | `{v}` |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-dimensional LAIATH telemetry archive forensics scanner.")
    ap.add_argument("--archive", required=True, help="Compressed archive (.7z/.tar.zst/.tar.gz/.tgz/.tar/.zip) or extracted directory.")
    ap.add_argument("--work-dir", required=True, help="Scratch directory for safe archive extraction.")
    ap.add_argument("--repo-root", default=None, help="Optional LAIATH git checkout root for D8 sibling-branch de-duplication.")
    ap.add_argument("--stall-min", type=float, default=10.0, help="Minutes of subagent inactivity before D9 flags a stale subagent transcript (default: 10).")
    ap.add_argument("--json-out", default=None, help="Optional path to write full JSON forensics report.")
    ap.add_argument("--md-out", default=None, help="Optional path to write Markdown triage summary.")
    args = ap.parse_args(argv)

    try:
        extract_root = extract_archive_safely(Path(args.archive), Path(args.work_dir))
        repo_root = Path(args.repo_root).resolve() if args.repo_root else None
        report = build_forensics_report(extract_root, str(args.archive), repo_root=repo_root, stall_min=args.stall_min)
    except ValueError as exc:
        print(f"telemetry_forensics: error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"telemetry_forensics: unexpected error: {exc}", file=sys.stderr)
        return 2

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.md_out:
        mp = Path(args.md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(render_markdown_summary(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
