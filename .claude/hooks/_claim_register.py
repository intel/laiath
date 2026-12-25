# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""YAML claim-batch parsing, atomic `claim_id` write-back under the per-task claims lock, inline batch file-back, and `SubagentStop` fallback registration.

`subagent:Agent` is in `deny_delivery_proved` and `registration_update_proved` (`claim_schema.json`), so `claim-dispatch-gate`
intercepts synchronous `claim-audit-dispatcher` calls from both main and subagent authors directly. `claim-author-register-gate`
remains the `SubagentStop` safety net for runs where a dispatcher call went unintercepted (for example under a test override):
it reads the YAML batch the author wrote, runs the same entry checks as the dispatch gate, and declares the claims with hook-assigned ids.

`yaml_entries(text)` -> `(entries, problems)`: one entry object per sequence item in a claim batch YAML file (mapping keys in any order,
one-line scalars, block lists of scalars, and nested mappings of string / list-of-string values). A shape this reader does not read is a problem,
never a guess. Total over any text.
`register_specs(rows, owner, entries, root, tasks=None)` -> `(specs, pairs, problems)`: the `declared` rows to append and the `(label, claim id)` pairs; any
problem refuses the whole file and writes nothing.

Stdlib plus `_claim_schema`, `_safe_io`, `_sidechain`, and `_hook_errors`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time

try:  # POSIX
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

import _claim_schema as S
import _safe_io as IO
import _sidechain

YAML_ITEM = re.compile(r"^(\s*)-\s+([A-Za-z_]+)\s*:(.*)$")
YAML_SEQ = re.compile(r"^(\s*)-(?:\s+(.*))?$")
YAML_KEY = re.compile(r"^(\s+)([A-Za-z_]+)\s*:\s*(.*)$")
CID = re.compile(r"^c(\d{1,9})$")
ID_LOOKING = re.compile(r"c\d+", re.I)

CLAIMS_YAML_PATH_RE = re.compile(r"^\.laiath/tasks/(?P<task>[^/]+)/claims/(?P<name>[a-z0-9-]+)\.yaml$")
_INLINE_TASK_RE = re.compile(r"(?<![A-Za-z0-9_.-])\.laiath/tasks/([A-Za-z0-9_.-]+)")


def caller_prefix(payload):
    """Caller prefix for `claims/<caller>-<slug>.yaml`: `agent_type` iff `_sidechain.is_subagent_payload(payload)` is true, else `'main'`."""
    is_sub, _aid, atype, _tp = _sidechain.resolve_sidechain(payload)
    if not is_sub:
        return "main"
    return atype if isinstance(atype, str) and atype.strip() else ""


def claims_yaml_prefix_error(spec, payload):
    """None when `spec` is `.laiath/tasks/<task>/claims/<caller>-<slug>.yaml` with `<slug>` non-empty; else an error string naming the expected path."""
    caller = caller_prefix(payload)
    task_seg = "<task>"
    if isinstance(spec, str) and spec.startswith(".laiath/tasks/"):
        parts = spec.split("/")
        if len(parts) >= 3 and parts[2] and parts[2] not in (".", "..") and "\\" not in parts[2]:
            task_seg = parts[2]
    who = caller or "<agent_type>"
    expected = f".laiath/tasks/{task_seg}/claims/{who}-<slug>.yaml"
    if not isinstance(spec, str) or "\\" in spec or ".." in spec.split("/"):
        return f"expected {expected}, got {spec!r}"
    m = CLAIMS_YAML_PATH_RE.fullmatch(spec)
    if not m or not caller:
        return f"expected {expected}, got {spec!r}"
    name = m.group("name")
    if not name.startswith(caller + "-") or len(name) <= len(caller) + 1:
        return f"expected {expected}, got {spec!r}"
    return None


def claims_yaml_task_error(spec, root):
    """None when the task dir `spec` names holds a `task.json` (a real task), else a one-line error with the corrective action (a task name
    glued from two names, or a misspelled one, has no `task.json`). A spec that is not a task path is left to the prefix check."""
    if not isinstance(spec, str) or not isinstance(root, str) or not root:
        return None
    m = CLAIMS_YAML_PATH_RE.fullmatch(spec)
    if not m:
        return None
    task = m.group("task")
    if os.path.isfile(os.path.join(root, ".laiath", "tasks", task, "task.json")):
        return None
    shown = os.path.realpath(root)               # the root the gate resolved against (the main repo root), named so a worktree caller sees it
    return (f"task dir {shown}/.laiath/tasks/{task} has no task.json; "
            f"fix: use the exact task name (ls {shown}/.laiath/tasks) in the claims path, a worktree caller included, or run task.py create for a new task.")


def task_of_file(path, root):
    """`.laiath/tasks/<name>` when `path` resolves to `<root>/.laiath/tasks/<name>/claims/<x>.yaml`, else `""`."""
    if not isinstance(root, str) or not root or not isinstance(path, str) or not path.strip():
        return ""
    try:
        real_root = os.path.realpath(root)
        p = path.strip()
        cand = p if os.path.isabs(p) else os.path.join(root, p)
        real_path = os.path.realpath(cand)
        tasks_root = os.path.join(real_root, ".laiath", "tasks")
        if not real_path.startswith(tasks_root + os.sep):
            return ""
        rel = real_path[len(tasks_root) + len(os.sep):]
        parts = rel.split(os.sep)
        if len(parts) == 3 and parts[0] and parts[1] == "claims" and parts[2].endswith(".yaml") and len(parts[2]) > 5 and not parts[2].startswith("."):
            return f".laiath/tasks/{parts[0]}"
    except (OSError, ValueError):
        pass
    return ""


def _is_json_container_text(text):
    t = (text or "").strip()
    try:
        json.loads(t)
        return True
    except Exception:
        return bool(S._FENCE.search(t))


def inline_task(text, root):
    """Explicit `.laiath/tasks/<name>` named outside the JSON array in an inline dispatcher prompt when exactly one existing task directory is named, else `""`."""
    if not isinstance(root, str) or not root or not isinstance(text, str) or not text.strip():
        return ""
    t = text.strip()
    try:
        json.loads(t)
        return ""
    except Exception:
        pass
    m = S._FENCE.search(t)
    outside = (t[:m.start()] + "\n" + t[m.end():]) if m else t
    try:
        real_tasks = os.path.realpath(os.path.join(root, ".laiath", "tasks"))
    except (OSError, ValueError):
        return ""
    found = set()
    for match in _INLINE_TASK_RE.finditer(outside):
        name = match.group(1).rstrip(".")
        if not name or name in (".", ".."):
            continue
        try:
            cand = os.path.realpath(os.path.join(root, ".laiath", "tasks", name))
        except (OSError, ValueError):
            continue
        if cand.startswith(real_tasks + os.sep) and os.path.isdir(cand):
            found.add(f".laiath/tasks/{name}")
    return next(iter(found)) if len(found) == 1 else ""


def batch_task(text, root):
    """Task directory `.laiath/tasks/<name>` for any registration call (`CLAIMS-YAML:` path or inline JSON), else `""`."""
    if not isinstance(root, str) or not root or not isinstance(text, str) or not text.strip():
        return ""
    if not _is_json_container_text(text):
        yls = S._YAML_LINE.findall(text)
        if len(yls) == 1:
            spec = yls[0].split("#", 1)[0].strip()
            return task_of_file(spec, root) if CLAIMS_YAML_PATH_RE.fullmatch(spec) else ""
        if yls:
            return ""
    return inline_task(text, root)


def task_claim_files(root, task_rel, which="own"):
    """Discover claim YAML files under `<task>/claims/` inside `root`: `which='own'` -> `claims/*.yaml`, `which='null'` -> `claims/plan-*.yaml`."""
    if which not in ("own", "null"):
        raise ValueError(f"unknown which: {which!r}")
    if not isinstance(root, str) or not root or not isinstance(task_rel, str) or not task_rel.strip():
        return []
    if os.path.isabs(task_rel) or "\\" in task_rel or ".." in task_rel.split("/"):
        return []
    rel = task_rel.strip().strip("/")
    if not rel:
        return []
    if rel.startswith(".laiath/"):
        cands = [rel]
    elif "/" not in rel:
        cands = [rel, os.path.join(".laiath", rel), os.path.join(".laiath", "tasks", rel)]
    else:
        cands = [rel, os.path.join(".laiath", rel)]
    try:
        real_root = os.path.realpath(root)
    except (OSError, ValueError):
        return []
    claims_dir = None
    real_claims = None
    for base in cands:
        cand = os.path.join(root, base, "claims")
        try:
            rc = os.path.realpath(cand)
        except (OSError, ValueError):
            continue
        if (rc == real_root or rc.startswith(real_root + os.sep)) and os.path.isdir(rc):
            claims_dir = cand
            real_claims = rc
            break
    if claims_dir is None:
        return []
    out = []
    try:
        names = sorted(os.listdir(claims_dir))
    except OSError:
        return []
    for name in names:
        if name.startswith(".") or not name.endswith(".yaml"):
            continue
        if which == "null" and not name.startswith("plan-"):
            continue
        full = os.path.join(claims_dir, name)
        try:
            rf = os.path.realpath(full)
            if not rf.startswith(real_claims + os.sep):
                continue
            if stat.S_ISREG(os.stat(rf).st_mode):
                out.append(full)
        except (OSError, ValueError):
            continue
    return out


# HOOK-CHANGE-TRIAGE claim-register-parity: a comment-only claim value registered as text and a quoted claim with a trailing comment was refused; failure was "registration read '# note' where the step reader counts it unreadable, and refused `claim: \"x\" # why` which the step reader reads as x"; verdict: HOOK-WRONG; evidence: check-findings.md review 2061290a (two LOW); registration refuses what the step reader reads differently
def _after_quote_ok(rest):
    """True when `rest` (the text after a closing quote) is empty or a ` # comment`, as the step reader's quoted read ends at the closing quote."""
    return not rest.strip() or (rest[:1].isspace() and rest.strip().startswith("#"))


def scalar(v):
    """A plain, single-quoted or double-quoted scalar of one line (a trailing ` # comment` after a closing quote is dropped), else None (an alias, a flow value, a block scalar, an unclosed quote)."""
    v = v.strip()
    if v[:1] == '"':
        try:
            r, end = json.JSONDecoder().raw_decode(v)
        except (ValueError, RecursionError):
            return None
        return r if isinstance(r, str) and _after_quote_ok(v[end:]) else None
    if v[:1] == "'":
        i = 1
        while i < len(v):
            if v[i] == "'":
                if v[i + 1:i + 2] == "'":
                    i += 2
                    continue
                return v[1:i].replace("''", "'") if _after_quote_ok(v[i + 1:]) else None
            i += 1
        return None
    v = re.split(r"\s#", v, maxsplit=1)[0].strip()
    return None if not v or v[0] in "&*![{|>" else v


def entry_blocks(lines):
    """Return `[(start, end), ...]` line index slices for top-level sequence entries in `lines`."""
    seq_indent = None
    starts = []
    end_limit = len(lines)
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#") or stripped in ("---", "..."):
            continue
        if seq_indent is None:
            m_seq = YAML_SEQ.match(ln)
            if m_seq:
                seq_indent = len(m_seq.group(1))
                starts.append(i)
            continue
        cur_indent = len(ln) - len(ln.lstrip())
        m_seq = YAML_SEQ.match(ln)
        if m_seq and len(m_seq.group(1)) <= seq_indent:
            starts.append(i)
        elif cur_indent < seq_indent:
            end_limit = i
            break
    if not starts:
        return []
    return list(zip(starts, starts[1:] + [end_limit]))


# HOOK-CHANGE-TRIAGE 2026-11-29 claim-refusal-construct-hint: _claim_register.py the four "cannot be read" refusals name the first unsupported construct and its file line;
# failure was "entry 1: the claim text cannot be read (no hint which construct failed)"; verdict: HOOK-WRONG; evidence: _construct_hint and the yaml_entries refusal sites below name the construct, the old text gave no hint; action: hook fixed (text only, accepted and refused inputs unchanged)
_NEWLINE_ENDS = ("", "\n", "\r\n", "\r")


def _file_line_numbers(text):
    """`(endings, numbers)` per `splitlines()` piece of `text`: the line break that ended the piece, and its 1-based file line (only `\\n`, `\\r\\n` and `\\r` start a new file line; U+2028, U+2029, U+0085 split a piece but not a file line)."""
    ends, nums, n = [], [], 1
    for piece in text.splitlines(True):
        body = piece.splitlines()[0] if piece else ""
        end = piece[len(body):]
        ends.append(end)
        nums.append(n)
        if end in _NEWLINE_ENDS:
            n += 1
    return ends, nums


def _quote_closed(v):
    """True when the quoted scalar `v` (first char `"` or `'`) has a closing quote on its line."""
    q, i = v[0], 1
    while i < len(v):
        if q == '"' and v[i] == "\\":
            i += 2
            continue
        if v[i] == q:
            if q == "'" and v[i + 1:i + 2] == "'":
                i += 2
                continue
            return True
        i += 1
    return False


_CONSTRUCTS = {"|": "block scalar indicator '|'", ">": "block scalar indicator '>'", "[": "flow list value '['", "{": "flow mapping value '{'",
               "&": "anchor '&'", "*": "alias '*'", "!": "tag '!'"}


def _unsupported(v):
    """The name of the unsupported construct `scalar(v)` refuses on a value line, or None when the cause is none of the named ones."""
    v = v.strip()
    if not v or scalar(v) is not None:
        return None
    if v[0] in _CONSTRUCTS:
        return _CONSTRUCTS[v[0]]
    if v[0] in "\"'" and not _quote_closed(v):
        return "unclosed quote"
    return None


def _construct_hint(text, scan, advice):
    """`; <construct> at line <n>; write it in the plain form: <advice>` for the first unsupported construct in `scan`, else "".
    `scan` is `[(index into text.splitlines(), value text on that line or None)]`; a U+2028-class line break on a line wins over a value on it. Text only: nothing accepted or refused changes."""
    try:
        ends, nums = _file_line_numbers(text)
        for idx, v in scan:
            if ends[idx] not in _NEWLINE_ENDS:
                return f"; U+{ord(ends[idx][0]):04X} character at line {nums[idx]}; write it in the plain form: remove the character or replace it with a plain space"
            c = _unsupported(v) if v is not None else None
            if c:
                return f"; {c} at line {nums[idx]}; write it in the plain form: {advice}"
    except (IndexError, TypeError):
        pass
    return ""


def _key_scan(block, a, start, first_indent):
    """`_construct_hint` scan of the entry key at `block[start]` and its continuation lines (indices shifted by `a`, the entry's first line)."""
    scan = []
    for j in range(start, len(block)):
        ln = block[j]
        mk = YAML_KEY.match(ln)
        if j > start and mk and len(mk.group(1)) <= first_indent:
            break
        if ln.lstrip().startswith("-") and j > start:
            v = ln.lstrip()[1:]
        elif mk:
            v = mk.group(3).strip()
        else:
            v = None
        scan.append((a + j, v))
    return scan


def yaml_entries(text):
    """`(entries, problems)` of a claim batch YAML text (`claims/<agent>-<slug>.yaml`). A new entry without a usable label gets `claim-<k>-<sha1>`."""
    lines = text.splitlines() if isinstance(text, str) else []
    blocks = entry_blocks(lines)
    if not blocks:
        return [], ["claim file lists no claim"]
    seq_indent = len(YAML_SEQ.match(lines[blocks[0][0]]).group(1))
    entries, problems, val_is_flow = [], [], {}
    for k, (a, b) in enumerate(blocks, 1):
        raw_block = lines[a:b]
        m_seq = YAML_SEQ.match(raw_block[0])
        if not m_seq or len(m_seq.group(1)) != seq_indent:
            problems.append(f"entry {k}: inconsistent sequence indentation")
            continue
        head = YAML_ITEM.match(raw_block[0])
        if not head:
            head_scan = [(a, m_seq.group(2))] + [(a + t, None) for t in range(1, b - a)]
            problems.append(f"entry {k}: the claim entry cannot be read" + _construct_hint(text, head_scan, "start the entry with a key, as '- label: <name>'"))
            continue
        first_indent = head.start(2)
        block = [f"{' ' * first_indent}{head.group(2)}:{head.group(3)}"] + list(raw_block[1:])
        e, dup_keys, bad_blocks, key_line, i = {}, [], [], {}, 0
        while i < len(block):
            m = YAML_KEY.match(block[i])
            i += 1
            if not m or len(m.group(1)) != first_indent:
                continue
            key_indent, key, val = len(m.group(1)), m.group(2), m.group(3).strip()
            key_line.setdefault(key, i - 1)
            if key in e:
                dup_keys.append(key)
            if key == "claim":
                e[key] = None if val.startswith("#") else scalar(val)       # `claim: # note`: no value on this line, the step reader counts it unreadable
                # HOOK-CHANGE-TRIAGE claim-register-parity: plain continuation truncated silently; failure was "registration kept only 'first part' while the step reader joined 'first part second part'"; verdict: HOOK-WRONG; evidence: the step reader joins a plain continuation line, so registration refuses a value the step reader would read differently
                nxt = next((x for x in block[i:] if x.strip() and not x.lstrip().startswith("#")), None)
                if e[key] is not None and nxt is not None and len(nxt) - len(nxt.lstrip()) > key_indent:
                    e[key] = None                      # a value that continues on a deeper line is refused whole, never cut to its first line
            elif key == "evidence" and not val:
                items = []
                while i < len(block) and (
                    not block[i].strip() or block[i].lstrip().startswith("#") or block[i].lstrip().startswith("-")
                ):
                    s_ln = block[i].lstrip()
                    if s_ln.startswith("-"):
                        items.append(scalar(s_ln[1:]))
                    i += 1
                e[key] = items if all(isinstance(x, str) for x in items) else None
            elif key == "evidence":
                e[key] = None
            elif not val:
                j = i
                while j < len(block) and (not block[j].strip() or block[j].lstrip().startswith("#")):
                    j += 1
                if j < len(block) and block[j].lstrip().startswith("-") and (len(block[j]) - len(block[j].lstrip())) >= key_indent:
                    items = []
                    while i < len(block) and (
                        not block[i].strip() or block[i].lstrip().startswith("#")
                        or (block[i].lstrip().startswith("-") and (len(block[i]) - len(block[i].lstrip())) >= key_indent)
                    ):
                        s_ln = block[i].lstrip()
                        if s_ln.startswith("-"):
                            items.append(scalar(s_ln[1:]))
                        i += 1
                    e[key] = items if all(isinstance(x, str) for x in items) else None
                    if e[key] is None:
                        bad_blocks.append(key)
                elif j < len(block) and (sub_peek := YAML_KEY.match(block[j])) and len(sub_peek.group(1)) > key_indent:
                    nested = {}
                    bad_nested = False
                    while i < len(block):
                        ln = block[i]
                        if not ln.strip() or ln.lstrip().startswith("#"):
                            i += 1
                            continue
                        sub_m = YAML_KEY.match(ln)
                        if not sub_m or len(sub_m.group(1)) <= key_indent:
                            break
                        i += 1
                        sub_indent, sub_key, sub_val = len(sub_m.group(1)), sub_m.group(2), sub_m.group(3).strip()
                        if not sub_val:
                            sj = i
                            while sj < len(block) and (not block[sj].strip() or block[sj].lstrip().startswith("#")):
                                sj += 1
                            if sj < len(block) and block[sj].lstrip().startswith("-") and (len(block[sj]) - len(block[sj].lstrip())) >= sub_indent:
                                sub_items = []
                                while i < len(block):
                                    aln = block[i]
                                    if not aln.strip() or aln.lstrip().startswith("#"):
                                        i += 1
                                        continue
                                    a_ind = len(aln) - len(aln.lstrip())
                                    if a_ind < sub_indent or not aln.lstrip().startswith("-"):
                                        break
                                    sc = scalar(aln.lstrip()[1:])
                                    if sc is None:
                                        bad_nested = True
                                    else:
                                        sub_items.append(sc)
                                    i += 1
                                nested[sub_key] = None if bad_nested else sub_items
                            elif sub_key == "addresses":
                                nested["addresses"] = []
                            else:
                                bad_nested = True
                        elif key == "amendment" and sub_key == "addresses":
                            bad_nested = True if (_addrs := _parse_inline_list(sub_val)) is None else (nested.update({"addresses": _addrs}) or bad_nested)
                        else:
                            sc = scalar(sub_val)
                            if sc is None:
                                bad_nested = True
                            else:
                                nested[sub_key] = sc
                    e[key] = None if bad_nested else nested
                    if e[key] is None:
                        bad_blocks.append(key)
                elif key == "amendment":
                    e[key] = {}
                else:
                    e[key] = scalar(val)
            elif key in ("amendment", "withdraw") and val.startswith("{"):
                if key == "withdraw":
                    val_is_flow[k] = True
                e[key] = _parse_inline_map(val)          # a one-line flow mapping reads like its block form; None keeps the old refusal
            elif key == "amendment":
                e[key] = None
            elif val.lower() in ("true", "false"):
                e[key] = val.lower() == "true"
            else:
                e[key] = scalar(val)
        if dup_keys:
            problems.append(f"entry {k}: duplicate key {', '.join(dup_keys)}")
            continue
        has_withdraw = isinstance(e.get("claim_id"), str) and bool(e["claim_id"].strip()) and "withdraw" in e and e["withdraw"] is not None
        if ("claim" not in e or not isinstance(e["claim"], str)) and not has_withdraw:
            hint = _construct_hint(text, _key_scan(block, a, key_line["claim"], first_indent), "write the claim on one line, as 'claim: \"<text>\"'") if "claim" in key_line else ""
            problems.append(f"entry {k}: the claim text cannot be read" + hint)
            continue
        if "evidence" in e and e["evidence"] is None:
            hint = _construct_hint(text, _key_scan(block, a, key_line["evidence"], first_indent), "'evidence:' then one indented '- \"<path>\"' line per item")
            problems.append(f"entry {k}: the evidence list cannot be read" + hint)
            continue
        if "amendment" in e and e["amendment"] is None:
            problems.append(f"entry {k}: the amendment mapping cannot be read; write it in block form: 'amendment:' then an indented 'reason: <text>' line")
            continue
        if "withdraw" in e and e["withdraw"] is None and val_is_flow.get(k):
            problems.append(f"entry {k}: the withdraw mapping cannot be read; write it in block form: 'withdraw:' then an indented 'reason: <text>' line")
            continue
        other_bad = [bk for bk in bad_blocks if bk not in ("evidence", "amendment")]
        if other_bad:
            hint = _construct_hint(text, _key_scan(block, a, key_line[other_bad[0]], first_indent), f"'{other_bad[0]}:' then one indented '- <one-line value>' line per item")
            problems.append(f"entry {k}: the {other_bad[0]} value cannot be read" + hint)
            continue
        has_cid = isinstance(e.get("claim_id"), str) and bool(e["claim_id"].strip())
        label = e.get("label")
        if not isinstance(label, str) or not label.strip() or ID_LOOKING.fullmatch(label.strip()):
            if has_cid:
                e.pop("label", None)
            else:
                h = hashlib.sha1(S.norm_text(e["claim"]).encode("utf-8")).hexdigest()[:8]
                e["label"] = f"claim-{k}-{h}"
        entries.append(e)
    return entries, problems


def _render_field(k, v, prefix):
    """Format one entry key/value in the subset `yaml_entries` reads."""
    if isinstance(v, bool):
        return [f"{prefix}{k}: {'true' if v else 'false'}"]
    if isinstance(v, str):
        return [f"{prefix}{k}: {json.dumps(v)}"]
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return [f"{prefix}{k}:"] + [f"      - {json.dumps(x)}" for x in v]
    if isinstance(v, dict):
        lines = [f"{prefix}{k}:"]
        for sk, sv in v.items():
            if isinstance(sv, str):
                lines.append(f"      {sk}: {json.dumps(sv)}")
            elif isinstance(sv, list) and all(isinstance(x, str) for x in sv):
                lines.append(f"      {sk}:")
                lines.extend(f"        - {json.dumps(x)}" for x in sv)
            else:
                lines.append(f"      {sk}: {json.dumps(sv)}")
        return lines
    return [f"{prefix}{k}: {json.dumps(v)}"]


def render_inline(entries):
    """Render `entries` as a `claims:` YAML batch in `claim_fields` order (`claim` first, `claim_id` last)."""
    fields = S.schema()["claim_fields"]
    schema_keys = []
    for k in list(fields["required"]) + list(fields["optional"]):
        if k not in schema_keys:
            schema_keys.append(k)
    lines = ["claims:"]
    for e in entries:
        ordered = [k for k in schema_keys if k != "claim_id" and k in e]
        if "claim_id" in e:
            ordered.append("claim_id")
        if "claim" in ordered:
            ordered.remove("claim")
            ordered.insert(0, "claim")
        for idx, k in enumerate(ordered):
            lines.extend(_render_field(k, e[k], "  - " if idx == 0 else "    "))
    return "\n".join(lines) + "\n"


def inline_writable(entries):
    """Return a problem string unless every key of `entries` is in `claim_fields` and `yaml_entries(render_inline(entries))` reads back equal without `claim_id`."""
    if not isinstance(entries, list) or not entries:
        return "entry: inline batch has no entries to write"
    fields = S.schema()["claim_fields"]
    known = set(fields["required"]) | set(fields["optional"])
    cleaned = []
    for k, e in enumerate(entries, 1):
        if not isinstance(e, dict):
            return f"entry {k}: entry must be an object"
        unknown = [key for key in e if key not in known]
        if unknown:
            return f"entry {k}: unknown field {', '.join(unknown)}"
        cleaned.append({key: val for key, val in e.items() if key != "claim_id"})
    try:
        rendered = render_inline(cleaned)
        got, probs = yaml_entries(rendered)
    except Exception as exc:
        return f"entry: inline batch cannot be rendered ({type(exc).__name__})"
    if probs:
        return "entry: " + "; ".join(probs)
    if got != cleaned:
        return "entry: inline entry cannot be represented in claims YAML"
    return None


def _record_err(exc, hook_name="_claim_register", payload=None):
    try:
        import _hook_errors as HE
        HE.record_hook_error(hook_name or "_claim_register", exc, payload, "note")
    except Exception:
        pass


def _record_inline_err(hook_name, payload, reason):
    try:
        import _hook_errors as HE
        HE.record_deny(hook_name or "_claim_register", "error", payload, reason)
    except Exception:
        pass


def _stamp_yaml_claim_ids(text, label_to_id, conflict=None):
    """Internal implementation of `stamp_yaml_claim_ids` with optional conflict list."""
    if not isinstance(text, str) or not isinstance(label_to_id, dict) or not label_to_id:
        return None
    norm_map = {}
    for k, v in label_to_id.items():
        if not (isinstance(k, str) and S.norm_text(k) and isinstance(v, str) and CID.match(v)):
            continue
        nk = S.norm_text(k)
        if nk in norm_map and norm_map[nk] != v:
            return None
        norm_map[nk] = v
    if not norm_map:
        return None
    orig_entries, orig_probs = yaml_entries(text)
    if orig_probs or not orig_entries:
        return None
    label_counts = {}
    for e in orig_entries:
        lb = S.norm_text(e.get("label"))
        if lb:
            label_counts[lb] = label_counts.get(lb, 0) + 1
    if any(label_counts.get(lb, 0) > 1 for lb in norm_map):
        return None
    lines = text.splitlines()
    trailing_nl = text.endswith("\n")
    blocks = entry_blocks(lines)
    if len(blocks) != len(orig_entries):
        return None
    out_lines = list(lines[:blocks[0][0]])
    changed = False
    meta = []
    for k, (a, b) in enumerate(blocks, 1):
        block = list(lines[a:b])
        head = YAML_ITEM.match(block[0])
        if not head:
            return None
        first_indent = head.start(2)
        first_key = head.group(2)
        cid_idx = 0 if first_key == "claim_id" else None
        label_idx = 0 if first_key == "label" else None
        claim_idx = 0 if first_key == "claim" else None
        for j in range(1, len(block)):
            m = YAML_KEY.match(block[j])
            if not m or len(m.group(1)) != first_indent:
                continue
            if m.group(2) == "claim_id" and cid_idx is None:
                cid_idx = j
            elif m.group(2) == "label" and label_idx is None:
                label_idx = j
            elif m.group(2) == "claim" and claim_idx is None:
                claim_idx = j
        raw_label_val = None
        if label_idx is not None:
            raw_label_val = scalar(head.group(3)) if label_idx == 0 else scalar(YAML_KEY.match(block[label_idx]).group(3))
        has_label_line = isinstance(raw_label_val, str) and bool(raw_label_val.strip()) and not ID_LOOKING.fullmatch(raw_label_val.strip())
        entry_label = S.norm_text(orig_entries[k - 1].get("label"))
        want_cid = norm_map.get(entry_label)
        meta.append((has_label_line, want_cid))
        if want_cid:
            if cid_idx is not None:
                cur_val = scalar(head.group(3)) if cid_idx == 0 else scalar(YAML_KEY.match(block[cid_idx]).group(3))
                if cur_val != want_cid:
                    msg = f"stamp-id-conflict: label={entry_label} existing={cur_val} offered={want_cid}"
                    if conflict is not None:
                        conflict.append(msg)
                    _record_err(ValueError(msg))
                    return None
            else:
                if label_idx is not None and (label_idx > 0 or head.group(3).strip()):
                    insert_at = label_idx + 1
                elif claim_idx is not None and (claim_idx > 0 or head.group(3).strip()):
                    insert_at = claim_idx + 1
                else:
                    insert_at = len(block)
                block.insert(insert_at, f"{' ' * first_indent}claim_id: {want_cid}")
                changed = True
        out_lines.extend(block)
    out_lines.extend(lines[blocks[-1][1]:])
    if not changed:
        return text
    candidate = "\n".join(out_lines) + ("\n" if trailing_nl else "")
    chk_entries, chk_probs = yaml_entries(candidate)
    if chk_probs or len(chk_entries) != len(orig_entries):
        return None
    for orig_e, chk_e, (has_label_line, want_cid) in zip(orig_entries, chk_entries, meta):
        exp_cid = want_cid if want_cid is not None else orig_e.get("claim_id")
        if chk_e.get("claim_id") != exp_cid:
            return None
        skip = {"claim_id"}
        if not has_label_line:
            skip.add("label")
        if {kf: vf for kf, vf in orig_e.items() if kf not in skip} != {kf: vf for kf, vf in chk_e.items() if kf not in skip}:
            return None
    return candidate


def stamp_yaml_claim_ids(text, label_to_id):
    """Return `text` with `claim_id: <cid>` inserted per matched entry label at first-key indent, verified by round-trip `yaml_entries`, or None.

    Never overwrites a differing existing `claim_id` (records `stamp-id-conflict` to `_hook_errors` and returns None); an equal `claim_id` is a no-op.
    Returns None when `label_to_id` matches more than one entry.
    """
    return _stamp_yaml_claim_ids(text, label_to_id)


class _ClaimsLock:
    """Exclusive per-task `<task>/claims/.lock` matching `_claim_ledger._Lock`."""

    def __init__(self, path, wait):
        self.path, self.wait, self.fh = path, wait, None

    def __enter__(self):
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        self.fh = open(self.path, "a+")
        deadline = time.monotonic() + self.wait
        while True:
            try:
                if fcntl:
                    fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    self.fh.close()
                    self.fh = None
                    raise TimeoutError("claim batch lock wait exceeded")
                time.sleep(0.02)

    def __exit__(self, *exc):
        if self.fh is not None:
            try:
                if fcntl:
                    fcntl.flock(self.fh, fcntl.LOCK_UN)
                else:
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                self.fh.close()
        return False


def persist_batch(root, yaml_path, pairs, wait=None):
    """Stamp `pairs` into `yaml_path` under the per-task `<task>/claims/.lock` after ledger release; failures go to `_hook_errors`."""
    if not pairs or not isinstance(root, str) or not root or not isinstance(yaml_path, str) or not yaml_path.strip():
        return False
    try:
        wait = S.const("lock_wait_s") if wait is None else wait
        real_root = os.path.realpath(root)
        cand = yaml_path if os.path.isabs(yaml_path) else os.path.join(root, yaml_path)
        full = os.path.realpath(cand)
        if not full.startswith(real_root + os.sep):
            _record_err(ValueError(f"persist_batch: path outside root: {yaml_path}"))
            return False
        if not os.path.isfile(full):
            _record_err(FileNotFoundError(f"persist_batch: missing batch file: {yaml_path}"))
            return False
        lock_path = os.path.join(os.path.dirname(full), ".lock")
        with _ClaimsLock(lock_path, wait):
            raw = IO.read_text(full, S.YAML_MAX_BYTES)
            conflict = []
            stamped = _stamp_yaml_claim_ids(raw, dict(pairs), conflict=conflict)
            if stamped is None:
                if not conflict:
                    _record_err(ValueError(f"persist_batch: stamp failed for {yaml_path}"))
                return False
            if stamped != raw:
                IO.replace_text(full, stamped)
            return True
    except Exception as e:
        _record_err(e)
        return False


DISPATCH_KEY = "dispatches"
DISPATCH_ITEMS_MAX = 50
BIND_SCAN_FILES_MAX = 400


def _dispatch_list(raw_val):
    """The `dispatches:` items of one entry: a one-line JSON-string scalar holding a list of objects; anything else reads as no items."""
    sc = scalar(raw_val)
    if sc is None:
        return []
    try:
        v = json.loads(sc)
    except (ValueError, RecursionError):
        return []
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _dispatch_line(indent, items):
    return " " * indent + DISPATCH_KEY + ": " + json.dumps(json.dumps(items, separators=(",", ":"), ensure_ascii=True), ensure_ascii=True)


def edit_dispatches(text, fn):
    """Return `text` with the hook-written `dispatches:` line of each stamped entry replaced by `fn(claim_id, items)` (a new list, or None for no change),
    verified by a round trip of `yaml_entries` (every other key unchanged), or None when nothing changed or the file cannot be read back."""
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    blocks = entry_blocks(lines)
    if not blocks:
        return None
    orig_entries, orig_probs = yaml_entries(text)
    if orig_probs or len(orig_entries) != len(blocks):
        return None
    out = list(lines[:blocks[0][0]])
    changed = False
    for a, b in blocks:
        block = list(lines[a:b])
        head = YAML_ITEM.match(block[0])
        if head:
            fi = head.start(2)
            keys = [(0, head.group(2), head.group(3))]
            for j in range(1, len(block)):
                m = YAML_KEY.match(block[j])
                if m and len(m.group(1)) == fi:
                    keys.append((j, m.group(2), m.group(3)))
            cid_at = next(((j, v) for j, k, v in keys if k == "claim_id"), None)
            d_at = next(((j, v) for j, k, v in keys if k == DISPATCH_KEY), None)
            cid = scalar(cid_at[1]) if cid_at else None
            if cid and (d_at is None or d_at[0] > 0):
                items = _dispatch_list(d_at[1]) if d_at else []
                new = fn(cid, [dict(i) for i in items])
                if new is not None and new != items:
                    line = _dispatch_line(fi, new[-DISPATCH_ITEMS_MAX:])
                    if d_at:
                        block[d_at[0]] = line
                    else:
                        block.insert(cid_at[0] + 1, line)
                    changed = True
        out.extend(block)
    out.extend(lines[blocks[-1][1]:])
    if not changed:
        return None
    candidate = "\n".join(out) + ("\n" if text.endswith("\n") else "")
    chk, probs = yaml_entries(candidate)
    if probs or len(chk) != len(orig_entries):
        return None
    for o, c in zip(orig_entries, chk):
        if {k: v for k, v in o.items() if k != DISPATCH_KEY} != {k: v for k, v in c.items() if k != DISPATCH_KEY}:
            return None
    return candidate


def _rewrite_locked(root, full, fn, wait=None):
    """Read `full` under its per-task claims lock, apply `edit_dispatches(text, fn)`, write back; True when written. Failures go to `_hook_errors`."""
    try:
        wait = S.const("lock_wait_s") if wait is None else wait
        with _ClaimsLock(os.path.join(os.path.dirname(full), ".lock"), wait):
            raw = IO.read_text(full, S.YAML_MAX_BYTES)
            new = edit_dispatches(raw, fn)
            if new is None:
                return False
            IO.replace_text(full, new)
            return True
    except Exception as e:
        _record_err(e)
        return False


def _all_claim_yamls(root):
    """Claim YAML files of every task under `root` (newest first, at most `BIND_SCAN_FILES_MAX`), regular files inside the root only."""
    import glob
    out = []
    try:
        real_root = os.path.realpath(root)
        for f in glob.glob(os.path.join(real_root, ".laiath", "tasks", "*", "claims", "*.yaml")):
            try:
                rf = os.path.realpath(f)
                if rf.startswith(real_root + os.sep) and stat.S_ISREG(os.stat(rf).st_mode):
                    out.append((os.stat(rf).st_mtime, rf))
            except (OSError, ValueError):
                continue
    except Exception as e:
        _record_err(e)
        return []
    out.sort(reverse=True)
    return [f for _m, f in out[:BIND_SCAN_FILES_MAX]]


def record_dispatches(root, yaml_path, cids, tool_use_id, at, caller, wait=None):
    """Append one `{tool_use_id, at, dispatcher_agent_id: null, caller}` item to each entry of `cids` (one item per claim per call: a repeat of the same
    `tool_use_id` is not appended twice). `yaml_path` names the batch file; None looks the ids up in the task claim files. Returns the claim ids written."""
    cids = {c for c in cids or () if isinstance(c, str) and CID.match(c)}
    if not cids or not isinstance(tool_use_id, str) or not tool_use_id.strip() or not isinstance(root, str) or not root:
        return []
    done = []

    def fn(cid, items):
        if cid not in cids or any(i.get("tool_use_id") == tool_use_id for i in items):
            return None
        done.append(cid)
        return items + [{"tool_use_id": tool_use_id, "at": at, "dispatcher_agent_id": None, "caller": caller}]

    try:
        if yaml_path:
            cand = yaml_path if os.path.isabs(yaml_path) else os.path.join(root, yaml_path)
            full = os.path.realpath(cand)
            files = [full] if full.startswith(os.path.realpath(root) + os.sep) and os.path.isfile(full) else []
        else:
            files = []
            for f in _all_claim_yamls(root):
                try:
                    raw = IO.read_text(f, S.YAML_MAX_BYTES)
                except Exception:
                    continue
                if any(re.search(r"claim_id:\s*[\"']?" + c + r"[\"']?\s*$", raw, re.M) for c in cids):
                    files.append(f)
        for f in files:
            _rewrite_locked(root, f, fn, wait)
    except Exception as e:
        _record_err(e)
    return sorted(set(done), key=lambda c: int(c[1:]))


def bind_dispatcher(root, tool_use_id, agent_id, wait=None):
    """Set `dispatcher_agent_id` on every `dispatches:` item with this `tool_use_id` and a null id, in the task claim files; returns the claim ids bound
    (empty when no item matches: nothing is written). Bounded scan, fail-open."""
    if not (isinstance(tool_use_id, str) and tool_use_id.strip() and isinstance(agent_id, str) and agent_id.strip() and isinstance(root, str) and root):
        return []
    bound = []

    def fn(cid, items):
        hit = False
        for i in items:
            if i.get("tool_use_id") == tool_use_id and i.get("dispatcher_agent_id") is None:
                i["dispatcher_agent_id"] = agent_id
                hit = True
        if not hit:
            return None
        bound.append(cid)
        return items

    try:
        for f in _all_claim_yamls(root):
            try:
                raw = IO.read_text(f, S.YAML_MAX_BYTES)
            except Exception:
                continue
            if DISPATCH_KEY not in raw or tool_use_id not in raw:
                continue
            _rewrite_locked(root, f, fn, wait)
    except Exception as e:
        _record_err(e)
    return sorted(set(bound), key=lambda c: int(c[1:]) if CID.match(c) else 0)


def file_inline_batch(root, task_rel, caller, entries, pairs, hook_name=None, payload=None, wait=None):
    """Create `<task_rel>/claims/<caller>-inline-<first cid>.yaml` exclusively under the per-task claims lock; returns the path or None."""
    if not isinstance(root, str) or not root or not isinstance(task_rel, str) or not task_rel.strip():
        return None
    if not isinstance(caller, str) or not caller.strip() or not entries or not pairs:
        return None
    caller_clean = caller.strip()
    if "/" in caller_clean or "\\" in caller_clean or ".." in caller_clean:
        return None
    task_clean = task_rel.strip().strip("/")
    if os.path.isabs(task_clean) or "\\" in task_clean or ".." in task_clean.split("/") or not task_clean.startswith(".laiath/tasks/"):
        return None
    label_map = {}
    cids = []
    for lb, cid in pairs:
        if not (isinstance(lb, str) and S.norm_text(lb) and isinstance(cid, str) and CID.match(cid)):
            return None
        label_map[S.norm_text(lb)] = cid
        cids.append(cid)
    first_cid = pairs[0][1]
    if not (isinstance(first_cid, str) and CID.match(first_cid)):
        return None
    stamped = []
    for e in entries:
        if not isinstance(e, dict):
            return None
        cid = label_map.get(S.norm_text(e.get("label")))
        if not cid:
            return None
        item = dict(e)
        item["claim_id"] = cid
        stamped.append(item)
    try:
        rendered = render_inline(stamped)
        chk_entries, chk_probs = yaml_entries(rendered)
    except Exception as e:
        _record_err(e, hook_name, payload)
        return None
    if chk_probs or chk_entries != stamped:
        _record_err(ValueError("file_inline_batch: round-trip mismatch"), hook_name, payload)
        return None
    try:
        real_root = os.path.realpath(root)
        real_tasks = os.path.realpath(os.path.join(root, ".laiath", "tasks"))
        claims_dir = os.path.join(root, task_clean, "claims")
        real_claims = os.path.realpath(claims_dir)
        if not real_claims.startswith(real_tasks + os.sep) or not real_claims.startswith(real_root + os.sep):
            _record_err(ValueError(f"file_inline_batch: task outside root: {task_rel}"), hook_name, payload)
            return None
        full = os.path.join(claims_dir, f"{caller_clean}-inline-{first_cid}.yaml")
        real_full = os.path.realpath(full)
        if not real_full.startswith(real_claims + os.sep):
            _record_err(ValueError(f"file_inline_batch: path outside claims dir: {full}"), hook_name, payload)
            return None
        wait = S.const("lock_wait_s") if wait is None else wait
        lock_path = os.path.join(claims_dir, ".lock")
        with _ClaimsLock(lock_path, wait):
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | IO.BINARY
            fd = os.open(full, flags, 0o644)
            try:
                data = rendered.encode("utf-8")
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view):]
                os.fsync(fd)
            except BaseException:
                os.close(fd)
                try:
                    os.unlink(full)
                except OSError:
                    pass
                raise
            os.close(fd)
        return full
    except FileExistsError as e:
        _record_err(e, hook_name, payload)
        _record_inline_err(hook_name, payload, f"inline-file-exists: {', '.join(cids)}: {e}")
        return None
    except Exception as e:
        _record_err(e, hook_name, payload)
        _record_inline_err(hook_name, payload, f"inline-file-write: {', '.join(cids)}: {e}")
        return None


def register_specs(rows, owner, entries, root, tasks=None):
    """`(specs, pairs, problems)`; ids are `c<k>` above every id the ledger holds, the data is what the entry guard writes for the same entry."""
    problems = []
    session = owner.rsplit(":", 1)[0]
    for k, e in enumerate(entries, 1):
        problems += [f"entry {k}: {p}" for p in S.validate_claim(e, root, session)]
    if not problems:
        problems += S.batch_problems(entries)
    if problems:
        return [], [], problems
    taken = {r["claim_id"] for r in rows if isinstance(r, dict) and isinstance(r.get("claim_id"), str)}
    top = max([int(m.group(1)) for m in map(CID.match, taken) if m] or [0])
    specs, pairs = [], []
    for i, e in enumerate(entries, 1):
        cid = f"c{top + i}"
        t = tasks[i - 1] if tasks is not None and i - 1 < len(tasks) else ""
        specs.append(("declared", cid, owner, S.entry_to_data(e, "declared", S.evidence_hashes(e["evidence"], root), task=t), None))
        pairs.append((S.norm_text(e["label"]), cid))
    return specs, pairs, []


def register_specs_partial(rows, owner, entries, root, tasks=None):
    """`(specs, pairs, dropped, problems)` for the SubagentStop fallback only (issue 33 change 3A, DR-C): the entries that pass the entry
    checks register, and each entry that does not is named in `dropped` as `entry k (label): problem` so the caller records a ledger row for
    it (never silent). A batch-level problem of the kept entries, or no valid entry at all, refuses the whole file like `register_specs`
    (`problems`, nothing written). The synchronous dispatch gate keeps the atomic `register_specs`."""
    session = owner.rsplit(":", 1)[0]
    kept, kept_tasks, dropped = [], [], []
    for k, e in enumerate(entries, 1):
        bad = S.validate_claim(e, root, session)
        t = tasks[k - 1] if tasks is not None and k - 1 < len(tasks) else ""
        if bad:
            dropped.append(f"entry {k} ({S.norm_text(e.get('label')) if isinstance(e, dict) else '?'}): " + "; ".join(bad))
        else:
            kept.append(e)
            kept_tasks.append(t)
    if not kept:
        return [], [], [], [d for d in dropped]
    specs, pairs, problems = register_specs(rows, owner, kept, root, tasks=kept_tasks if tasks is not None else None)
    if problems:
        return [], [], [], problems
    return specs, pairs, dropped, []


def _parse_inline_map(raw):
    """Parse a single-line YAML flow mapping (`{reason: "text", addresses: [f1, f2]}`) into a dict whose values are strings or lists of strings, else None.
    A trailing ` # comment` is allowed; an empty `{}` reads as `{}`. Anything else (nesting, an alias, an unclosed quote) is None."""
    if not isinstance(raw, str) or not raw.strip().startswith("{"):
        return None
    s = raw.strip()
    parts, cur, quote, esc, depth, end = [], [], "", False, 0, None
    for i in range(1, len(s)):
        c = s[i]
        if quote:
            cur.append(c)
            if quote == '"' and esc:
                esc = False
            elif quote == '"' and c == "\\":
                esc = True
            elif c == quote:
                quote = ""
            continue
        if c in "\"'":
            quote = c
            cur.append(c)
        elif c == "[":
            depth += 1
            cur.append(c)
        elif c == "]":
            depth -= 1
            cur.append(c)
        elif c == "{":
            return None
        elif c == "}" and depth == 0:
            end = i
            break
        elif c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    if end is None or quote or depth != 0:
        return None
    tail = s[end + 1:]
    if tail.strip() and not (tail[:1].isspace() and tail.lstrip().startswith("#")):
        return None
    parts.append("".join(cur))
    out = {}
    if len(parts) == 1 and not parts[0].strip():
        return out
    for part in parts:
        if not part.strip():
            return None
        k, sep, v = part.partition(":")
        k, v = k.strip(), v.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or k in out or not v:
            return None
        val = _parse_inline_list(v) if v.startswith("[") else scalar(v)
        if val is None:
            return None
        out[k] = val
    return out


def _parse_inline_list(raw):
    """Parse a single-line YAML flow list (`[]` or `[item1, "item2"]`) of strings into `list[str]`, else None."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s.startswith("["):
        return None
    i, n, items = 1, len(s), []
    while i < n and s[i].isspace():
        i += 1
    if i < n and s[i] == "]":
        tail = s[i + 1:]
        return [] if (not tail.strip() or (tail[:1].isspace() and tail.lstrip().startswith("#"))) else None
    while i < n:
        while i < n and s[i].isspace():
            i += 1
        if i >= n or s[i] in ",]":
            return None
        ch = s[i]
        if ch == '"':
            start = i
            i += 1
            esc = False
            while i < n:
                c = s[i]
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    i += 1
                    break
                i += 1
            else:
                return None
            val = scalar(s[start:i])
            if val is None:
                return None
            while i < n and s[i].isspace():
                i += 1
        elif ch == "'":
            start = i
            i += 1
            while i < n:
                if s[i] == "'":
                    if i + 1 < n and s[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            else:
                return None
            val = scalar(s[start:i])
            if val is None:
                return None
            while i < n and s[i].isspace():
                i += 1
        else:
            start = i
            while i < n and s[i] not in ",]":
                if s[i] in "[{}":
                    return None
                i += 1
            if i >= n:
                return None
            tok = s[start:i].strip()
            if "#" in tok and re.search(r"(?:^|\s)#", tok):
                return None
            val = scalar(tok)
            if val is None:
                return None
        items.append(val)
        if i >= n:
            return None
        if s[i] == ",":
            i += 1
            continue
        if s[i] == "]":
            tail = s[i + 1:]
            return items if (not tail.strip() or (tail[:1].isspace() and tail.lstrip().startswith("#"))) else None
        return None
    return None
