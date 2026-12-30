#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SubagentStop hook: per-case accounting for `implement` reports.

Every validation-testset case the dispatch prompt cites (whole-word id, or
`wp:` list containing a WP token named in the prompt) must appear in the final
report on a line with the id and PASS / NOT-MINE (or GPU-DEFERRED for GPU E2E
cases). Otherwise blocks: the `reason` holds the full required `### WP tests` row
format / recovery commands (the subagent's next instruction) and a one-sentence plain
The block prints no `systemMessage`.
Also records the agent's tool-call count into the task's subtasks ledger
(`actual_calls`) for the item whose `brief` equals the dispatch's `WP-BRIEF:` line.
Fails open (exit 0, no output) on any error.
"""

import json
import os
import glob
import re
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_HERR_IMPORT_ERR = None
try:
    import _hook_errors as _herr
    import _handback
except Exception as _e:  # imported by subtask-autoclose: never exit at module level
    _herr = None
    _HERR_IMPORT_ERR = f"{type(_e).__name__}: {_e}"

NAME = "implement-tests-gate"

HERE_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _live_children_now(payload):
    """Live non-audit children of the stopping agent (fail-open `[]`): a report judged while a child runs is premature."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import _subagent_live
        return _subagent_live.stop_live_ids(payload)
    except Exception:
        return []



def _root():
    return os.environ.get("CLAUDE_PROJECT_DIR") or HERE_ROOT


def _first_user_prompt(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("type") != "user":
                continue
            content = (rec.get("message") or {}).get("content", rec.get("content"))
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            return ""
    return ""


def _find_testset(prompt):
    if "validation-testset" not in prompt:
        return None
    for name in re.findall(r"\.laiath/tasks/([\w.\-]+)/", prompt.replace("\\", "/")):
        p = os.path.join(_root(), ".laiath", "tasks", name, "validation-testset.yaml")
        if os.path.isfile(p):
            return p
    return None


def _word(cid, text):
    return re.search(r"(?<![\w-])" + re.escape(cid) + r"(?![\w-])", text) is not None


_VERDICT = r"(PASS(?:ED)?|FAIL(?:ED)?|ERROR|INCOMPLETE|NOT-MINE)(?![\w-])"


# On a prose line the verdict is the word that directly follows the id (`U1: PASS`, `U1/U2 PASS`, `U1 `cmd` PASS`), across only connectors, other U ids and a command span; a verdict word
# further on (`(U1/U2): 6 tests ... PASS then allow`) belongs to the sentence, not to the row.
# HOOK-CHANGE-TRIAGE hook-parity: row token accepts a letter suffix like ult_rows.py; failure was "U2c row parsed by the script, not by the hook"; verdict: HOOK-WRONG; evidence: ult_rows.py accepts a row id such as U2c, so the hook accepts the same suffix.
_PROSE_GAP = r"(?:[\s:=,/&+()\[\]*_~>.\-\u2013\u2014]|U\d+[a-z]*(?![\w-])|and\b|all\b|rows?\b|ran\b|result\b|is\b|are\b|`[^`]*`)*"


_HEADER_FIRST = ("key", "u", "u<n>", "id", "case")


def _col_idx(cells):
    """(verdict index, summary index) of a table header row by cell name (a cell starting `result` / `summary`), else None each."""
    low = [c.strip().lower() for c in cells]
    return (next((i for i, c in enumerate(low) if c.startswith("result")), None),
            next((i for i, c in enumerate(low) if c.startswith("summary")), None))


# HOOK-CHANGE-TRIAGE 2026-11-28: the verdict is read from the header's `result` column, not the last cell, so a `summary` column cannot move it; failure was "a PASS row hid a failure behind a piped tail: the gate judged the verdict word only"; verdict: HOOK-WRONG; evidence: a PASS row carries the log's count line in a summary cell; action: hook fixed.
def _row_claims_pass(u: str, ln: str, vidx=None) -> bool:
    """True when the row of ULT id `u` claims PASS, judged from the row's own verdict word only.

    Table row: the verdict is the leading word of the result cell (the header's `result` column when `vidx` names it,
    else the last non-empty cell; markdown emphasis stripped); a word inside the cell body (`0 failed`, `3 PASS`) never changes it.
    Other line: the first upper-case verdict word after the id; a line holding NOT-MINE claims nothing.
    """
    if not _word(u, ln):
        return False
    s = ln.strip()
    if s.startswith("|") and s.endswith("|"):
        raw = [c.strip() for c in re.split(r"(?<!\\)\|", s)[1:-1]]
        if vidx is not None and vidx < len(raw):
            cell = raw[vidx]
        else:
            cells = [c for c in raw if c]
            cell = cells[-1] if cells else ""
        m = re.match(_VERDICT, cell.lstrip("*_`~( "), re.IGNORECASE) if cell else None
        return bool(m) and m.group(1).upper() in ("PASS", "PASSED")
    if "NOT-MINE" in ln:
        return False
    idm = re.search(r"(?<![\w-])" + re.escape(u) + r"(?![\w-])", ln)
    m = re.match(_PROSE_GAP + r"(?<![\w-])" + _VERDICT, ln[idm.end():])
    return bool(m) and m.group(1) in ("PASS", "PASSED")


# HOOK-CHANGE-TRIAGE 2026-11-28: _claims_pass judges a non-table (prose) line with _row_claims_pass instead of skipping it; failure was "test_ult_plain_line_verdict_is_the_first_verdict_word: out is None"; verdict: HOOK-WRONG; evidence: test_implement_tests_gate.py:318-331 (kept unchanged) and _row_claims_pass docstring "Other line: the first upper-case verdict word"; action: hook fixed.
def _claims_pass(u, lines):
    """True when any line of `lines` is a PASS claim for `u`; a table row reads its verdict from the nearest header row above it, a prose line is judged alone."""
    vidx = None
    for ln in lines:
        st = ln.strip()
        if not (st.startswith("|") and st.endswith("|")):
            vidx = None
            if _row_claims_pass(u, ln):
                return True
            continue
        raw = re.split(r"(?<!\\)\|", st)[1:-1]
        if raw and raw[0].strip().lower() in _HEADER_FIRST and _col_idx(raw)[0] is not None:
            vidx = _col_idx(raw)[0]
            continue
        if _row_claims_pass(u, ln, vidx):
            return True
    return False


def _brief_re():
    """The one `WP-BRIEF:` pattern, defined in implement-dispatch-gate.py; a failed load fails open (a pattern that never matches)."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_idg_brief_re", os.path.join(os.path.dirname(os.path.abspath(__file__)), "implement-dispatch-gate.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.BRIEF_RE
    except Exception:
        return re.compile(r"(?!)")


BRIEF_RE = _brief_re()


def _tool_calls(tpath):
    ids = set()
    with open(tpath, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("type") != "assistant":
                continue
            content = (rec.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id"):
                    ids.add(b["id"])
    return len(ids)


WP_NAME_RE = re.compile(r"^(?:WP|FIX)[\w.+-]*\.md$")
ULT_HEAD_RE = re.compile(r"^##\s+ULT\b", re.M)
EDIT_TOOLS = ("Write", "Edit", "MultiEdit", "NotebookEdit")


def _brief_rel(prompt):
    """The single WP- or FIX-basename brief path of the prompt (`.laiath/tasks/<t>/wp/{WP,FIX}*.md`) or None."""
    briefs = set(BRIEF_RE.findall(prompt.replace("\\", "/")))
    if len(briefs) != 1:
        return None
    rel = briefs.pop()
    return rel if WP_NAME_RE.match(os.path.basename(rel)) else None


def _wp_brief(prompt, root):
    """Brief text when the prompt names exactly one WP brief that reads and has a `## ULT`
    heading (WP mode); else None."""
    rel = _brief_rel(prompt)
    if not rel:
        return None
    try:
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    return text if ULT_HEAD_RE.search(text) else None

HEREDOC_RE = re.compile(r"(<<-?\s*(['\"]?)(\w+)\2[^\n]*)\n.*?\n[ \t]*\3[ \t]*(?=\n|$)", re.S)
VS_ALLOWED = ("lint", "impact", "summary", "replay", "required", "redteam", "integrity", "skipcheck")


def _vs_write_sub(command):
    """The validation_status.py subcommand of a status-writing call in `command`, else None."""
    cmd = HEREDOC_RE.sub(lambda m: m.group(1), str(command or ""))
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        toks = list(lex)
    except ValueError:
        return None
    for i, t in enumerate(toks[:-1]):
        if os.path.basename(t.replace("\\", "/")) != "validation_status.py":
            continue
        sub = toks[i + 1]
        if not re.match(r"^[A-Za-z][\w-]*$", sub):
            continue
        if sub not in VS_ALLOWED:
            return sub
        if sub == "integrity" and "--accept" in toks[i + 2:]:
            return sub
    return None


def _agent_transcript(p):
    aid = str(p.get("agent_id") or "")
    if not aid:
        return None
    name = "agent-" + aid + ".jsonl"
    atp = p.get("agent_transcript_path")
    if atp and os.path.isfile(atp):
        return atp
    tp = str(p.get("transcript_path") or "")
    if not tp:
        return None
    if os.path.basename(tp) == name and os.path.isfile(tp):
        return tp
    base = tp[:-6] if tp.endswith(".jsonl") else tp
    cand = os.path.join(base, "subagents", name)
    if os.path.isfile(cand):
        return cand
    d = os.path.dirname(tp)
    if os.path.basename(d) == "subagents":
        d = os.path.dirname(os.path.dirname(d))
    for hit in glob.glob(os.path.join(glob.escape(d), "*", "subagents", name)):
        return hit
    return None


RC24_IDS = ("run-denied", "stage-rows", "ult-rows", "no-record", "wp-tests")
RC15_STOP = "A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked"
RC24_NEXT = "Report every cited testset case id and every stage ULT row on its own line with PASS, NOT-MINE or GPU-DEFERRED"
MSG_FIRST_MAX, MSG_LINE_MAX = 1300, 400     # playbook R4 and section 7: first-message bytes, bytes per line


def _cut(text, limit):
    """`text` cut to `limit` bytes on a character boundary, `...` marking a cut."""
    b = text.encode("utf-8", "replace")
    return text if len(b) <= limit else b[:limit - 3].decode("utf-8", "ignore") + "..."


def _msg(verdict, rid, what, nxt, details=(), stop=""):
    """Hook message contract (SID-009 M1): verdict line, NEXT on line 2, optional DETAIL lines, STOP. Every line is cut to
    MSG_LINE_MAX bytes; DETAIL lines (the dynamic lists) are dropped from the end, with one `more cut` line, until the message fits
    MSG_FIRST_MAX bytes, so verdict, NEXT and STOP always stay."""
    if _herr is not None:
        line1, overflow = _herr.lead_line("implement-tests-gate", verdict, rid, _herr.tier_prefix("RC24") if rid in RC24_IDS else "", what)
        if overflow:
            details = [overflow] + list(details)
    else:
        line1 = f"implement-tests-gate: {verdict} ({rid}) \u2014 {what}"
    head = [_cut(line1, MSG_LINE_MAX), _cut(f"NEXT: {nxt}", MSG_LINE_MAX)]
    tail = [_cut(f"STOP: {stop}", MSG_LINE_MAX)] if stop else []
    det = [_cut(f"DETAIL: {d}", MSG_LINE_MAX) for d in details]

    def size(ds):
        return len("\n".join(head + ds + tail).encode("utf-8", "replace"))
    if size(det) > MSG_FIRST_MAX:
        cut_n = 0
        while det and size(det + ["DETAIL: ... %d more line(s) cut; the next block lists the rest" % (cut_n + 1)]) > MSG_FIRST_MAX:
            det.pop()
            cut_n += 1
        det.append("DETAIL: ... %d more line(s) cut; the next block lists the rest" % cut_n)
    return "\n".join(head + det + tail)


RUN_DENY_REASON = _msg(
    "denied", "run-denied", "a WP or FIX brief implement runs no validation_status.py write subcommand.",
    "an implement runs no test, lint or sweep itself; run the brief's ## ULT row commands directly, as written, instead of validation_status.py <sub>.",
    ["an implement runs no test, lint or sweep itself; it runs only its brief's ## ULT rows directly; recorded case runs go through main's runner; a FIX brief ends with "
     "`FIX-READY: <ids>`."],
    RC15_STOP + "; a denied command is not retried through another route.")


def _run_deny(p):
    if p.get("agent_type") != "implement":
        return
    ti = p.get("tool_input")
    if _vs_write_sub((ti or {}).get("command") if isinstance(ti, dict) else None) is None:
        return
    tpath = _agent_transcript(p)
    if tpath is None:
        if _herr is not None:
            _herr.record_note(NAME, "run-deny-no-transcript", "run-deny found no transcript for agent " + str(p.get("agent_id")), p.get("session_id"))
        return
    if _wp_brief(_first_user_prompt(tpath), _root()) is None:
        return
    if _herr is not None:
        _herr.record_deny(NAME, "deny", p, RUN_DENY_REASON)
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny",
        "permissionDecisionReason": _herr.repeat_form(NAME, p, RUN_DENY_REASON) if _herr is not None else RUN_DENY_REASON}}, ensure_ascii=False))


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


def _ult_rows(text):
    """{U id: [command spans]} from the brief's `## ULT` section (to the next H2)."""
    m = ULT_HEAD_RE.search(text)
    body = re.split(r"^##\s", text[m.end():], maxsplit=1, flags=re.M)[0]
    rows = {}
    for ln in body.splitlines():
        # HOOK-CHANGE-TRIAGE hook-parity: row token accepts a letter suffix like ult_rows.py; failure was "U2c row parsed by the script, not by the hook"; verdict: HOOK-WRONG; evidence: ult_rows.py accepts a row id such as U2c, so the hook accepts the same suffix.
        rm = re.match(r"^\|\s*(U\d+[a-z]*)\s*\|", ln)
        if not rm:
            continue
        cells = _split_table_cells(ln.strip())
        while cells and not cells[-1].strip():
            cells.pop()
        last = cells[-1] if len(cells) > 1 else ""
        rows[rm.group(1)] = [_collapse(sp.replace("\\|", "|")) for sp in re.findall(r"`([^`]+)`", last)]
    return rows


def _tool_uses(tpath):
    with open(tpath, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("type") != "assistant":
                continue
            content = (rec.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_use" and isinstance(b.get("input"), dict):
                    yield b


def _bash_commands(tpath):
    return [_collapse(str(b["input"].get("command", ""))) for b in _tool_uses(tpath) if b.get("name") == "Bash"]


def _edits_brief(tpath, rel):
    for b in _tool_uses(tpath):
        if b.get("name") in EDIT_TOOLS and str(b["input"].get("file_path", "")).replace("\\", "/").endswith(rel):
            return True
    return False


def _parse_ts(v):
    from datetime import datetime, timezone
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _agent_start(tpath):
    best = None
    with open(tpath, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            d = _parse_ts(rec.get("timestamp")) if isinstance(rec, dict) and rec.get("timestamp") else None
            if d and (best is None or d < best):
                best = d
    return best


def _latest_records(task_dir, start):
    """Latest record per case written at/after agent start (missing jsonl = no records)."""
    latest = {}
    for name in ("validation-pending.jsonl", "validation-runs.jsonl"):
        try:
            f = open(os.path.join(task_dir, name), encoding="utf-8", errors="replace")
        except OSError:
            continue
        with f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(rec, dict) or not rec.get("case"):
                    continue
                d = _parse_ts(rec.get("timestamp"))
                if d is None or (start is not None and d < start):
                    continue
                cur = latest.get(rec["case"])
                if cur is None or d >= cur[0]:
                    latest[rec["case"]] = (d, str(rec.get("outcome")))
    return {k: v[1] for k, v in latest.items()}


def _record_calls(p, prompt, tpath):
    briefs = set(BRIEF_RE.findall(prompt.replace("\\", "/")))
    if len(briefs) != 1:
        return
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import subtasks
    os.chdir(_root())  # ledger resolution walks up from cwd
    try:
        ledger = subtasks.resolve_subtasks_file()
    except subtasks.SubtasksError:
        return
    if not ledger.is_file():
        return
    subtasks.record_agent_calls(
        ledger, briefs.pop(), p.get("agent_id") or os.path.basename(tpath), _tool_calls(tpath)
    )


_PAYLOAD = None


def _emit_block(notice, recovery):
    """Block the stop: `recovery` (full next steps) is the `reason` Claude reads; `notice` goes to the
    deny record only (no user systemMessage companion)."""
    if _herr is not None:
        _herr.record_deny(NAME, "block", _PAYLOAD, notice)
    print(json.dumps({
        "decision": "block",
        "reason": _herr.repeat_form(NAME, _PAYLOAD, recovery) if _herr is not None else recovery,
    }, ensure_ascii=False))


STAGE_RE = re.compile(r"^WP-BUILD-ULT(?:-[\w.-]+)?\.md$")
ULT_ROWS_LINE_RE = re.compile(r"^\s*ULT-ROWS:\s*(.+)$", re.M)
_ROWS_HEAD_RE = re.compile(r"^#{1,6}\s+ULT rows\s*$", re.I)
_KEY_CELL_RE = re.compile(r"^[\w.+-]+$")


def _report_table(text):
    """{key: 'PASS' | 'PASS-NO-SUMMARY' | 'NOT-MINE'} from the rows of the `### ULT rows` table (to the next heading).

    The `result` and `summary` columns are found by header name (a header row whose first cell is `key`); without a
    header the verdict is the last non-empty cell. A PASS row whose `summary` cell is empty, or a table with no
    `summary` column, is `PASS-NO-SUMMARY`."""
    out = {}
    in_table = False
    vidx = sidx = None
    for ln in text.splitlines():
        s = ln.strip()
        if re.match(r"^#{1,6}\s", s):
            in_table = bool(_ROWS_HEAD_RE.match(s))
            vidx = sidx = None
            continue
        if not in_table or not s.startswith("|"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", s.strip("|"))]
        if len(cells) < 2 or not _KEY_CELL_RE.match(cells[0]):
            continue
        if cells[0].lower() == "key" and _col_idx(cells)[0] is not None:
            vidx, sidx = _col_idx(cells)
            continue
        if vidx is not None:
            last = cells[vidx] if vidx < len(cells) else ""
        else:
            last = next((c for c in reversed(cells[1:]) if c), "")
        if last.startswith("PASS"):
            has_sum = sidx is not None and sidx < len(cells) and bool(cells[sidx])
            out.setdefault(cells[0], "PASS" if has_sum else "PASS-NO-SUMMARY")
        elif last.startswith("NOT-MINE:") and last[len("NOT-MINE:"):].strip():
            out.setdefault(cells[0], "NOT-MINE")
    return out


_WRAP_CMD = r"(?:(?:do|then|else)\s+)?(?:time\s+(?:-p\s+)?|!\s+|nohup\s+|env(?:\s+-u\s+\S+|\s+-\S+|\s+\w+=\S*)*\s+|timeout(?:\s+-\S+(?:\s+\d+\S*)?)*\s+\d+\S*\s+)*"
_WRAP_RE = re.compile(r"(^|[;&|(\n])(\s*)" + _WRAP_CMD + r"(?=\S)")


def _unwrapped(cmd):
    """The Bash call with a leading shell keyword (`do`, `then`, `else`), `time`, `!`, `nohup`, `env [-x] [VAR=v]...` or
    `timeout [opts] <secs>` dropped from each command of a `;`, `&&`, `||`, `|` or newline chain; the command itself is
    unchanged, so only a wrapper that adds no behaviour is looked through."""
    return _WRAP_RE.sub(r"\1\2", cmd)


def _ran(ult_rows, span, cmds, key):
    return ult_rows.ran(span, cmds, key) or ult_rows.ran(span, [_unwrapped(c) for c in cmds], key)


def _stage_rows_block(p, prompt, tpath, rel):
    """True after blocking: a Build+ULT stage report leaves required row keys unaccounted for."""
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import ult_rows
    task_rel = os.path.dirname(os.path.dirname(rel))
    m = ULT_ROWS_LINE_RE.search(prompt)
    req = ult_rows.required(os.path.join(_root(), task_rel), "wp/" + os.path.basename(rel),
                            m.group(1).strip() if m else None)
    text = _handback.report_text(p)
    has_heading = any(_ROWS_HEAD_RE.match(ln.strip()) for ln in text.splitlines())
    table = _report_table(text)
    cmds = [str(b["input"].get("command", "")) for b in _tool_uses(tpath) if b.get("name") == "Bash"]
    missing = []
    causes = {}
    for key, spans, src in req:
        got = table.get(key)
        if got == "NOT-MINE":
            continue
        ran_all = bool(spans) and all(_ran(ult_rows, sp, cmds, key) for sp in spans)
        if got == "PASS" and ran_all:
            continue
        if not ran_all:
            cause = "not_run"
        elif not has_heading:
            cause = "heading_missing"
        elif got == "PASS-NO-SUMMARY":
            cause = "summary_missing"
        else:
            cause = "ran_not_reported"
        causes[key] = cause
        missing.append("%s | %s" % (key, " && ".join(spans) if spans else "(unresolvable: %s)" % src))
    if not missing:
        return False
    kinds = sorted(set(causes.values()))
    block_cause = kinds[0] if len(kinds) == 1 else "mixed"
    if _herr is not None:
        _herr.append_event(_root(), {
            "event": "implement_tests_gate.stage_rows", "hook": NAME, "cause": block_cause, "row_causes": causes,
            "missing_keys": sorted(causes), "session_id": (_PAYLOAD or {}).get("session_id") if isinstance(_PAYLOAD, dict) else None})
    hints = {
        "not_run": "a row marked `not_run` has no Bash call that ran its command as written: run it.",
        "heading_missing": "a row marked `heading_missing` ran, but the report has no `### ULT rows` heading, so its table was not read: add that heading above the table.",
        "summary_missing": "a row marked `summary_missing` ran and is PASS, but its `summary` cell is empty or the table has no `summary` column: add a `summary` column with the log's pass/fail count line (for example `12 passed`) to every PASS row.",
        "ran_not_reported": "a row marked `ran_not_reported` ran, but the report's `### ULT rows` table has no PASS or NOT-MINE line for its key: add the row.",
    }
    _emit_block(
        "[IMPLEMENT BLOCKED] The report leaves stage ULT rows unaccounted for (cause: %s)." % block_cause,
        _msg("blocked", "stage-rows", "the report leaves %d stage ULT row(s) unaccounted for (cause: %s)." % (len(missing), block_cause),
             (RC24_NEXT + ": run each `not_run` command below, then report every key in the table."
              if "not_run" in kinds else
              RC24_NEXT + ": every row already ran; add each key to the table below (no re-run)."),
             ["unaccounted rows (cause | key | command):"]
             + ["  %s | %s" % (causes[mm.split(" | ", 1)[0]], mm) for mm in missing[:3]]
             + ["table form: `### ULT rows` heading, | key | command | result (PASS / NOT-MINE: why) | summary |; "
                "a PASS row needs the log's count line in summary."]
             + [hints[k] for k in kinds]
             + ["  %s | %s" % (causes[mm.split(" | ", 1)[0]], mm) for mm in missing[3:]],  # long tails are cut first, never the hints
             RC15_STOP + "; report a row you cannot run as NOT-MINE: why."))
    return True


def _valid_pause_hit(payload, role, kinds=None):
    """A valid pause (live agent, ...) means the stop is a wait, not a report: emit `valid_pause.hit`
    and return True. `kinds` limits the honoured kinds. Any failure returns False and the old check runs (fail open)."""
    try:
        import time
        from _valid_pause import valid_pause
        p = valid_pause(payload, role)
        if p is None or (kinds is not None and p.kind not in kinds):
            return False
        try:
            from _hook_errors import append_event
            sid = payload.get("session_id")
            append_event(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or "",
                         {"event_name": "valid_pause.hit", "timestamp": time.time(), "session_id": sid if isinstance(sid, str) else "",
                          "hook": NAME, "role": role, "kind": p.kind,
                          **(getattr(p, "extra", None) or {})})
        except Exception:
            pass
        return True
    except Exception:
        return False


def main():
    global _PAYLOAD
    if _herr is None:
        print(json.dumps({"systemMessage": f"HOOK-ERROR implement-tests-gate helper-import {_HERR_IMPORT_ERR}"}))
        sys.exit(0)
    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        p = json.loads(_raw)
    except Exception as e:
        _herr.hook_error(NAME, e, None, "open")
    _PAYLOAD = p
    _herr.fault_point(NAME)
    if isinstance(p, dict) and p.get("tool_name") == "Bash":
        _run_deny(p)
        return
    if not isinstance(p, dict) or p.get("agent_type") != "implement":
        return
    if _live_children_now(p):
        return  # live child or background task: per-case accounting waits for the real stop; subagent-live-hold holds this one
    if _valid_pause_hit(p, "subagent", ("live-agent", "live-shell", "wait-line")):
        return  # live-only kinds release the end-turn-while-live path; accounting is a correctness check
    tpath = p.get("agent_transcript_path")
    if not tpath or not os.path.isfile(tpath):
        return
    prompt = _first_user_prompt(tpath)
    try:
        _record_calls(p, prompt, tpath)
    except Exception:
        pass
    rel = _brief_rel(prompt)
    if rel and STAGE_RE.match(os.path.basename(rel)) and _stage_rows_block(p, prompt, tpath, rel):
        return  # stage branch runs before the stop_hook_active early return: it re-blocks
    if p.get("stop_hook_active"):
        return
    if rel and _edits_brief(tpath, rel):
        _emit_block("[IMPLEMENT BLOCKED] An implement edited its brief.",
                    _msg("blocked", "brief-edited", "an implement never edits its brief: " + rel + ".",
                         "restore the brief to its dispatched content and finish the work in code, tests and your report only.",
                         stop=RC15_STOP + "; do not edit the brief again, report any wrong brief content to the dispatcher."))
        return
    brief = _wp_brief(prompt, _root())
    if brief is not None:
        rows = _ult_rows(brief)
        lines = _handback.report_text(p).splitlines()
        cmds = _bash_commands(tpath)
        is_stage = bool(STAGE_RE.match(os.path.basename(rel or "")))  # stage rows: _stage_rows_block decided
        unacc = [u for u, spans in rows.items()
                 if not is_stage and _claims_pass(u, lines)
                 and not all(any(sp in c for c in cmds) for sp in spans)]
        undenied = [c for c in cmds if _vs_write_sub(c) is not None]
        note = ("HOOK-NOTE implement-tests-gate: implement ran validation_status.py "
                + str(_vs_write_sub(undenied[0])) + " (deny not applied): " + undenied[0][:120]) if undenied else ""
        if note and not unacc:
            if _herr is not None:
                _herr.record_note(NAME, "undenied-validation-run", note, p.get("session_id"))
        if unacc:
            if _herr is not None:
                _herr.append_event(_root(), {"event": "implement_tests_gate.ult_rows", "hook": NAME, "cause": "not_run",
                                             "missing_keys": sorted(unacc)})
            _emit_block(
                "[IMPLEMENT BLOCKED] The report leaves some ULT rows unaccounted for." + (" " + note if note else ""),
                _msg("blocked", "ult-rows", "ULT rows unaccounted for: " + ", ".join(unacc)
                     + " (cause: not_run; a PASS claim needs a Bash call that ran the row's command as written).",
                     RC24_NEXT + ": run each listed row's command directly (never validation_status.py run), then report it in your table.",
                     ["a row you cannot run is reported as NOT-MINE: why, in the row form | U<n> | command | result |; on a prose line the verdict word must directly follow U<n> (`U1: PASS`)."],
                     RC15_STOP + "; a blocked report is not resent unchanged, run the rows or report a row you cannot run as NOT-MINE: why."))
        return
    if BRIEF_RE.search(prompt.replace("\\", "/")):
        return
    ts_path = _find_testset(prompt)
    if not ts_path:
        return
    import yaml
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    from validation_lint import _is_gpu_e2e_case

    with open(ts_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cases = [c for c in (data or {}).get("cases", []) if isinstance(c, dict) and c.get("id")]
    wps = set(re.findall(r"wp[/\\](WP[\w-]+)\.md", prompt))
    briefs = set(BRIEF_RE.findall(prompt.replace("\\", "/")))
    if len(briefs) == 1:
        wps.add(os.path.basename(briefs.pop())[:-3])
    required = []
    for c in cases:
        cid = str(c["id"])
        cwp = c.get("wp")
        cwp = cwp if isinstance(cwp, list) else ([cwp] if cwp else [])
        if _word(cid, prompt) or any(str(w) in wps for w in cwp):
            required.append(c)

    lines = _handback.report_text(p).splitlines()
    missing = []
    for c in required:
        cid = str(c["id"])
        ok = ("PASS", "NOT-MINE") + (("GPU-DEFERRED",) if _is_gpu_e2e_case(c) else ())
        if not any(_word(cid, ln) and any(t in ln for t in ok) for ln in lines):
            missing.append(cid)
    if not missing:
        claimed = [str(c["id"]) for c in required
                   if c.get("machine") != "gpu" and not _is_gpu_e2e_case(c)
                   and any(_word(str(c["id"]), ln) and "PASS" in ln and "NOT-MINE" not in ln
                           for ln in lines)]
        recs = _latest_records(os.path.dirname(ts_path), _agent_start(tpath)) if claimed else None
        if recs is not None:
            bad = [f"{cid} (latest record: {recs[cid]})" if cid in recs else cid
                   for cid in claimed if recs.get(cid) != "PASS"]
            if bad:
                task = os.path.basename(os.path.dirname(ts_path))
                notice = "[IMPLEMENT BLOCKED] The report claims PASS for cases with no recorded validation run."
                recovery = _msg(
                    "blocked", "no-record", "no validation_status record for PASS claim(s): " + ", ".join(bad) + ".",
                    "run (one command per case): " + "; ".join(
                        "python .laiath/scripts/validation_status.py run .laiath/tasks/"
                        + task + " " + c.split(" ")[0] for c in bad),
                    stop=RC15_STOP + "; a blocked report is not resent unchanged, run the cases or drop the claim.")
                _emit_block(notice, recovery)
                return
    if missing:
        _emit_block(
            "[IMPLEMENT BLOCKED] The report leaves some cited validation cases unaccounted for.",
            _msg("blocked", "wp-tests", "unaccounted validation cases: " + ", ".join(missing) + ".",
                 RC24_NEXT + ": author the tests, run them to PASS, and add a '### WP tests' section to your report with one row per case.",
                 ["row form: | case | test (file::name) | command | result (PASS / GPU-DEFERRED (GPU E2E cases only) / "
                  "NOT-MINE: why) |"],
                 RC15_STOP + "; a blocked report is not resent without the WP tests section, add the missing rows or report a case you cannot cover as NOT-MINE: why."))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        if _herr is None:
            print(json.dumps({"systemMessage": f"HOOK-ERROR implement-tests-gate helper-import {_HERR_IMPORT_ERR}"}))
        else:
            _herr.hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
    sys.exit(0)
