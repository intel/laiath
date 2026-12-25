#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Required keys of a Build+ULT stage dispatch, and the exact simple-command matcher.

`required()` lists every key (stage rows, or U1 + the `ULT-ROWS:` rows, plus LINT) with its
command spans; `ran()` decides whether a Bash call ran a span (exact simple-command match).
Used by the implement stop hook (WP4b). Stdlib only.

CLI: python .laiath/scripts/ult_rows.py <task-dir> [--brief wp/<stage brief>] [--ult-rows "<tokens>"]
`--ult-rows` tokens: `none`, `all` (every stage row), `U<n>`, `<stem>`, `<stem>/U<n>`, or a backticked free command.
(no --brief: wp/WP-BUILD-ULT.md, else the one numbered wp/WP-BUILD-ULT-<k>.md; with several, --brief names the dispatched one)
"""
import argparse
import re
import shlex
import sys
from pathlib import Path

ULT_HEAD_RE = re.compile(r"^##\s+ULT\b", re.M)
LINT_KEY = "LINT"
_TOKEN_RE = re.compile(r"`[^`]*`(?:\s*\([^)]*\))?|[^\s,]+")
_STEM_RE = re.compile(r"^[\w.+-]+$")
STAGE_RE = re.compile(r"^WP-BUILD-ULT(?:-[\w.-]+)?\.md$")      # a stage brief name: the same pattern as implement-tests-gate.py STAGE_RE and implement-dispatch-gate.py STAGE_BRIEF_RE (any -<suffix>)
_SEPARATORS = {"&&", "||", ";", "|", "&", "\n", "(", ")", ";;"}


def _collapse(s):
    return " ".join(s.split())


def _split_table_cells(row):
    """Split a Markdown table row on unescaped `|` outside backtick spans."""
    cells, cur = [], []
    in_bt, escaped = False, False
    for ch in row:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\" and not in_bt:
            cur.append(ch)
            escaped = True
            continue
        if ch == "`":
            in_bt = not in_bt
            cur.append(ch)
            continue
        if ch == "|" and not in_bt:
            cells.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    cells.append("".join(cur))
    return cells


_UID = r"U(?:\d+[a-z]*|-[A-Za-z0-9]+-\d+)"
_EXPECTED_HEADER = "| id | requirement | design | est_min | command |"


def parse_rows(text, errors=None):
    """{U id: [collapsed backticked spans of the command cell]} from the `## ULT` section.

    The command cell is the column whose header cell reads `command`; without such a header it is the
    last cell. A row whose command cell has text but no backticked span appends a message naming the
    expected header to `errors` (when a list is given)."""
    m = ULT_HEAD_RE.search(text)
    if not m:
        return {}
    body = re.split(r"^##\s", text[m.end():], maxsplit=1, flags=re.M)[0]
    rows = {}
    cmd_col = None
    for ln in body.splitlines():
        rm = re.match(r"^\|\s*(%s)\s*\|" % _UID, ln)
        if not rm:
            if cmd_col is None and ln.lstrip().startswith("|"):
                hdr = [c.strip().lower() for c in _split_table_cells(ln.strip())]
                if "command" in hdr:
                    cmd_col = hdr.index("command")
            continue
        cells = _split_table_cells(ln.strip())
        while cells and not cells[-1].strip():
            cells.pop()
        if cmd_col is not None and cmd_col < len(cells):
            cell = cells[cmd_col]
        else:
            cell = cells[-1] if len(cells) > 1 else ""
        spans = [_collapse(sp.replace("\\|", "|")) for sp in re.findall(r"`([^`]+)`", cell)]
        if not spans and cell.strip() and errors is not None:
            errors.append("%s: command cell has no backticked command; expected header %s with the command in backticks"
                          % (rm.group(1), _EXPECTED_HEADER))
        rows[rm.group(1)] = spans
    return rows


def parse_tokens(line):
    """Tokens of an `ULT-ROWS:` value; a backticked free command stays whole with its `(<est>)`."""
    line = re.sub(r"^\s*ULT-ROWS:\s*", "", line or "")
    return [t.strip() for t in _TOKEN_RE.findall(line)]


def _read_rows(path, errors=None):
    try:
        return parse_rows(Path(path).read_text(encoding="utf-8", errors="replace"), errors)
    except OSError:
        return None


def required(task_dir, stage_rel, ult_rows_line):
    """[(key, spans, source)] every key the stage must account for."""
    task_dir = Path(task_dir)
    stage_errors = []
    stage_rows = _read_rows(task_dir / stage_rel, stage_errors) or {}
    out = []
    for msg in stage_errors:
        out.append(("BAD-%d" % (len(out) + 1), [], "%s: %s" % (stage_rel, msg)))
    if ult_rows_line is None:
        for u, spans in stage_rows.items():
            out.append((u, spans, str(stage_rel)))
    else:
        if "U1" in stage_rows:
            out.append(("U1", stage_rows["U1"], str(stage_rel)))
        bad = 0
        free = 0
        for tok in parse_tokens(ult_rows_line):
            if tok.lower() == "none":
                continue
            if tok.lower() == "all":                     # every row of the stage brief not yet in
                for u, spans in stage_rows.items():
                    if u not in [k for k, _, _ in out]:
                        out.append((u, spans, str(stage_rel)))
                continue
            if tok.startswith("`"):
                free += 1
                cmd = _collapse(tok[1:tok.rfind("`")])
                if cmd:
                    out.append(("X%d" % free, [cmd], "free command"))
                    continue
                bad += 1
                out.append(("BAD-%d" % (len(out) + 1), [], "%s: empty backticked free command" % tok))
                continue
            stem, _, uid = tok.partition("/")
            if not uid and re.match(r"^%s$" % _UID, stem) and not (task_dir / ("wp/%s.md" % stem)).exists():
                if stem in stage_rows:                   # a bare `U<n>`: that row of the stage brief (U1 is already in)
                    if stem not in [k for k, _, _ in out]:
                        out.append((stem, stage_rows[stem], str(stage_rel)))
                    continue
                out.append(("BAD-%d" % (len(out) + 1), [], "%s: no row %s in stage brief %s" % (tok, stem, stage_rel)))
                continue
            if not _STEM_RE.match(stem) or (uid and not re.match(r"^%s$" % _UID, uid)):
                out.append(("BAD-%d" % (len(out) + 1), [], "%s: not <stem>, <stem>/U<n> or U<n>" % tok))
                continue
            rel = "wp/%s.md" % stem
            rows = _read_rows(task_dir / rel)
            if not rows or (uid and uid not in rows):
                out.append(("BAD-%d" % (len(out) + 1), [], "%s: %s has no ULT rows" % (tok, rel) if not rows
                            else "%s: no row %s in %s" % (tok, uid, rel)))
                continue
            for u, spans in rows.items():
                if not uid or u == uid:
                    out.append(("%s-%s" % (stem, u), spans, rel))
    if (task_dir / "validation-testset.yaml").exists():
        name = task_dir.resolve().name
        out.append((LINT_KEY, ["python .laiath/scripts/validation_status.py lint .laiath/tasks/%s" % name],
                    "validation-testset.yaml"))
    return out


# The lexer drops quotes, so a quoted `();&|` and an unquoted one are the same token text.
# `_presplit` therefore swaps those characters for private-use ones where the lexer sees them
# quoted or escaped; `simple_commands` reads the raw token to tell a real punctuation run from a quoted one.
_PRIVATE = "\ue000\ue001\ue002\ue003\ue004"
_HIDE = str.maketrans("();&|", _PRIVATE)
_SHOW = str.maketrans(_PRIVATE, "();&|")


def _can_hide(text):
    """Quoted or escaped `();&|` are hidden only in a line that holds no private-use character already."""
    return not any(ch in text for ch in _PRIVATE)


def _presplit(cmd):
    """Unquoted newline -> ` ; `; drop an fd digit glued before an unquoted `<`/`>`; hide quoted or escaped `();&|`."""
    hide = _can_hide(cmd)
    out = []
    quote = None
    lq, esc, comment = None, False, False   # the lexer's own view of the text emitted so far

    def put(text):
        # the lexer sees the emitted text, so quote state is tracked on it (a `#` comment hides quotes from the lexer)
        nonlocal lq, esc, comment
        piece = []
        for ch in text:
            if comment:
                comment = ch != "\n"
            else:
                if hide and (lq or esc):
                    ch = ch.translate(_HIDE)
                if esc:
                    esc = False
                elif lq:
                    if ch == "\\" and lq == '"':
                        esc = True
                    elif ch == lq:
                        lq = None
                elif ch == "\\":
                    esc = True
                elif ch in "'\"":
                    lq = ch
                elif ch == "#":
                    comment = True
            piece.append(ch)
        out.append("".join(piece))

    i = 0
    while i < len(cmd):
        c = cmd[i]
        if quote:
            put(c)
            if c == "\\" and quote == '"' and i + 1 < len(cmd):
                i += 1
                put(cmd[i])
            elif c == quote:
                quote = None
        elif c == "\\" and i + 1 < len(cmd):
            put(c)
            i += 1
            put(cmd[i])
        elif c in "'\"":
            quote = c
            put(c)
        elif c == "\n":
            put(" ; ")
        elif c in "<>" and out and out[-1].isdigit() and (len(out) == 1 or out[-2].isspace()):
            out.pop()
            put(c)
        else:
            put(c)
        i += 1
    return "".join(out)


_HEREDOC = re.compile(r"(?<!<)<<(?!<)-?[ \t]*(['\"]?)(\w+)\1[^\n]*\n(.*?)\n\s*\2[ \t]*(?=\n|$)", re.S)


def _strip_heredocs(cmd):
    """Drop heredoc bodies (data, not commands); the operator line stays. Same logic as headless-main-gate.py."""
    return _HEREDOC.sub(lambda m: cmd[m.start():m.start(3)].split("\n")[0], cmd)


def simple_commands(cmd):
    """Simple commands of a shell line as token lists; [] when the quoting is unbalanced."""
    cmd = _strip_heredocs(cmd)
    marked = _can_hide(cmd)
    try:
        lex = shlex.shlex(_presplit(cmd), posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        toks = list(lex)
    except ValueError:
        return []
    cmds = []
    cur = []
    skip = False
    for r in toks:
        t = r.translate(_SHOW) if marked else r
        if skip:
            skip = False
            continue
        if t in _SEPARATORS:
            cmds.append(cur)
            cur = []
        elif t and all(ch in "<>&;|()" for ch in t) and ("<" in t or ">" in t):
            skip = True  # redirection operator: drop it and its target
        elif marked and r and all(ch in "();&|" for ch in r):
            cmds.append(cur)  # an unquoted punctuation run such as `);` or `))`
            cur = []
        else:
            cur.append(t)
    cmds.append(cur)
    out = []
    for c in cmds:
        while c and re.match(r"^[A-Za-z_]\w*=", c[0]):
            c = c[1:]
        if not c or c[0] == "cd":
            continue
        out.append(c)
    return out


def _lint_norm(cmds):
    out = []
    for c in cmds:
        c = list(c)
        if c and c[0] == "python3":
            c[0] = "python"
        if c:
            c[-1] = c[-1].rstrip("/") or c[-1]
        out.append(c)
    return out


def ran(span, bash_cmds, key=None):
    """True when the span's simple commands are a contiguous run of a Bash call's simple commands."""
    sp = simple_commands(span)
    if not sp:
        return False
    if key == LINT_KEY:
        sp = _lint_norm(sp)
    for c in bash_cmds:
        lst = simple_commands(c)
        if key == LINT_KEY:
            lst = _lint_norm(lst)
        for i in range(len(lst) - len(sp) + 1):
            if lst[i:i + len(sp)] == sp:
                return True
    return False


def default_brief(task_dir):
    """(brief, candidates): wp/WP-BUILD-ULT.md when it exists, else the one stage brief of wp/; brief is None when there are none or several."""
    if (Path(task_dir) / "wp" / "WP-BUILD-ULT.md").is_file():
        return "wp/WP-BUILD-ULT.md", []
    try:
        cands = sorted("wp/" + p.name for p in (Path(task_dir) / "wp").iterdir() if p.is_file() and STAGE_RE.match(p.name))
    except OSError:
        cands = []
    return (cands[0] if len(cands) == 1 else None), cands


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task_dir")
    ap.add_argument("--brief", default=None)
    ap.add_argument("--ult-rows", default=None)
    a = ap.parse_args(argv)
    if a.brief is None:
        a.brief, cands = default_brief(a.task_dir)
        if a.brief is None:
            if cands:
                print("ult_rows: %d stage briefs (%s); pass --brief wp/<the dispatched stage brief>" % (len(cands), ", ".join(cands)),
                      file=sys.stderr)
            else:
                print("ult_rows: no stage brief wp/WP-BUILD-ULT*.md in %s; pass --brief" % a.task_dir, file=sys.stderr)
            return 2
    if not (Path(a.task_dir) / a.brief).is_file():
        print("ult_rows: missing brief %s" % (Path(a.task_dir) / a.brief), file=sys.stderr)
        return 2
    req = required(a.task_dir, a.brief, a.ult_rows)
    for key, spans, src in req:
        print("ULT-ROW %s | %s" % (key, " && ".join(spans) if spans else "(unresolvable: %s)" % src))
    print("ULT-ROWS-REQUIRED n=%d keys=%s" % (len(req), ",".join(k for k, _, _ in req)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
