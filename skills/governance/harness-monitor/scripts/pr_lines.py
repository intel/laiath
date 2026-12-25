# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PR line counter (R9, plan C-PR): effective lines / added lines of a unified diff, from data-driven rules only.

`count(data, rules)` parses a `git diff` patch once; every path, extension and comment / test convention comes from the
rules dict (`pr_lines_rules.json` beside this module, see `load_rules`), so this module holds no path or language literal.

Per added line, first match wins: test (the file path matches a `test_path_globs` glob, or the line is inside a
`test_region`, or the hunk context matches a `test_hunk_context` regex) -> blank -> comment (inside an open `block`
pair, or starting with a `line` prefix) -> effective. Deleted lines are reported, never counted in `total`.
Invariant: total == effective + tests + comments + blank. An effective line is `code` when its file path matches a
`code_path_globs` glob (source files), else `other` (docs and data such as .md, .json, .yaml): effective == code + other.

A `test_region` rule `{start: [regex], open, close, end_stmt}` (single-character `open` / `close` / `end_stmt`): a context or
added line matching `start` opens a region; from that line the counter tracks the `open` / `close` depth over context
and added lines; the region ends on the line where the depth returns to 0 after an `open`, on an `end_stmt` at depth 0
before any `open`, or at the end of the hunk. Block-comment, code-string and region state reset at every hunk (a hunk starts at an
unknown file position, so a state opened before it is not known).

A symmetric block delimiter (open == close, e.g. a triple quote) that starts a stripped line opens a block comment; one
that appears after other code on the line, an odd number of times, opens a code string instead: its lines and the line that
closes it are effective (non-blank), so the count does not invert after a code string.
"""
import fnmatch
import json
import os
import re
from pathlib import Path

STATS = {'reads': 0}   # files actually read and counted (the memo hit does not read)
_MEMO = {}             # str(path) -> ((size, mtime_ns), result)
_RULES = {}            # str(rules path) -> parsed rules


def load_rules(path=None):
    """Parsed rules JSON (cached): `path`, else pr_lines_rules.json beside this module."""
    p = str(path) if path is not None else str(Path(__file__).resolve().with_name('pr_lines_rules.json'))
    r = _RULES.get(p)
    if r is None:
        with open(p, encoding='utf-8') as f:
            r = json.load(f)
        _RULES[p] = r
    return r


def _repo_path(rest):
    """Repo path = the `b/` side of the text after `diff --git `."""
    i, j = rest.rfind(' b/'), rest.rfind(' "b/')
    if j > i:
        return rest[j + 4:].rstrip('"')
    return rest[i + 3:] if i >= 0 else rest


def count(data, rules):
    """Count a unified diff (bytes). Returns total / effective / code / other / tests / comments / blank / deleted / files / binary_files."""
    globs = rules.get('test_path_globs') or []
    code_globs = rules.get('code_path_globs') or []
    by_ext = rules.get('by_ext') or {}
    regions = rules.get('test_region') or {}
    hunk_ctx = rules.get('test_hunk_context') or {}
    total = effective = code = tests = comments = blank = deleted = files = binary_files = 0
    in_hunk = False
    skip = True            # no `diff --git` seen yet: nothing to attribute
    binary = False
    path_test = hunk_test = path_code = False
    prefixes, blocks, ctx_rx, r_start = (), (), (), ()
    r_open = r_close = r_end = ''
    reg_on = seen = False
    depth = 0
    blk = None             # closing delimiter of the open block comment
    cs = None              # closing delimiter of an open code string (a symmetric delimiter opened after code)
    for line in data.decode('utf-8', 'replace').split('\n'):
        if in_hunk:
            c0 = line[:1]
            if c0 == '-':   # inside a hunk every `-` / `+` line is content (a header line only precedes the first `@@`)
                deleted += 1
                continue
            if c0 == '+' or c0 == ' ':
                s = line[1:].rstrip('\r')
                st = s.strip()
                in_region = False
                if r_start:
                    if not reg_on:
                        for rx in r_start:
                            if rx.search(s):
                                reg_on, depth, seen = True, 0, False
                                break
                    if reg_on:
                        in_region = True
                        for ch in s:
                            if ch == r_open:
                                depth += 1
                                seen = True
                            elif ch == r_close and seen:
                                depth -= 1
                                if depth <= 0:
                                    reg_on = False
                                    break
                            elif ch == r_end and depth == 0 and not seen:
                                reg_on = False
                                break
                is_comment = False
                if st:
                    if cs is not None:      # inside a code string: effective, never a comment
                        if cs in s:
                            cs = None
                    elif blk is not None:
                        is_comment = True
                        if blk in s:
                            blk = None
                    else:
                        for p in prefixes:
                            if st.startswith(p):
                                is_comment = True
                                break
                        else:
                            for o, e in blocks:
                                if st.startswith(o):
                                    is_comment = True
                                    if e not in st[len(o):]:
                                        blk = e
                                    break
                            else:
                                for o, e in blocks:   # an odd count of a symmetric delimiter after code opens a code string
                                    if o == e and st.count(o) % 2:
                                        cs = e
                                        break
                if c0 == ' ':
                    continue
                total += 1
                if path_test or hunk_test or in_region:
                    tests += 1
                elif not st:
                    blank += 1
                elif is_comment:
                    comments += 1
                else:
                    effective += 1
                    code += path_code
                continue
        if line.startswith('diff --git '):
            files += 1
            in_hunk = skip = binary = False
            path = _repo_path(line[11:].rstrip('\r'))
            ext = os.path.splitext(path)[1].lower()
            rule = by_ext.get(ext) or {}
            prefixes = tuple(rule.get('line') or ())
            blocks = tuple((b[0], b[1]) for b in rule.get('block') or ())
            rr = regions.get(ext) or {}
            r_start = [re.compile(p) for p in rr.get('start') or ()]
            r_open, r_close, r_end = rr.get('open') or '', rr.get('close') or '', rr.get('end_stmt') or ''
            ctx_rx = [re.compile(p) for p in hunk_ctx.get(ext) or ()]
            path_test = any(fnmatch.fnmatchcase('/' + path, g) for g in globs)
            path_code = any(fnmatch.fnmatchcase('/' + path, g) for g in code_globs)
        elif skip:
            continue
        elif line.startswith('@@'):
            if not binary:
                parts = line.split('@@', 2)
                ctx = parts[2] if len(parts) > 2 else ''
                hunk_test = any(rx.search(ctx) for rx in ctx_rx)
                in_hunk = True
                blk = cs = None
                reg_on = False
        elif line.startswith('GIT binary patch') or (line.startswith('Binary files ') and line.rstrip('\r').endswith(' differ')):
            if not binary:
                binary = True
                binary_files += 1
            in_hunk = False
    return dict(total=total, effective=effective, code=code, other=effective - code, tests=tests, comments=comments, blank=blank, deleted=deleted,
                files=files, binary_files=binary_files)


def for_path(path):
    """count() of a patch file with the default rules, memoised by (size, mtime_ns); None when the file is missing."""
    p = str(path)
    try:
        st = os.stat(p)
    except OSError:
        return None
    key = (st.st_size, st.st_mtime_ns)
    hit = _MEMO.get(p)
    if hit is not None and hit[0] == key:
        return hit[1]
    try:
        with open(p, 'rb') as f:
            data = f.read()
    except OSError:
        return None
    STATS['reads'] += 1
    res = count(data, load_rules())
    _MEMO[p] = (key, res)
    return res
