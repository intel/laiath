#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""gap_record.py - writer and checker of a task's harness-gap file.

The row schema, the file layout and the meaning of every field are owned by
docs/harness/gap-recording-guidance.md (Part B). When a gap is recorded and who
writes the row is owned by .laiath/workflow.md (Harness gaps and pausing).

  gap_record.py add --task DIR | --file PATH --stage S --area A --severity V
                    --instruction I --observed O --evidence E --cause C
                    --workaround W --proposal P [--status open] [--corrects HG-NNN]
  gap_record.py add --task DIR | --file PATH --seen-again HG-NNN --stage S --evidence E
                    [--observed O] [--workaround W]
  gap_record.py hook --task DIR | --file PATH --time T --hook H --target X --message M --decision D
                    --effect E --logged-at L [--gap-row HG-NNN|none]
  gap_record.py scan-denies --events FILE --task DIR | --file PATH [--session ID] [--write] [--min N]
  gap_record.py hook-scan --log JSONL --task DIR | --file PATH [--write]
  gap_record.py check FILE [--coverage --log JSONL]
  gap_record.py close HG-NNN --evidence E [--by HG-MMM|COMMIT] [--stage S] --task DIR | --file PATH
  gap_record.py block HG-NNN --trigger T --evidence E --depends-on D [--stage S] --task DIR | --file PATH
  gap_record.py carry HG-NNN --from OTHER_TASK_DIR|FILE [--entry E<n>] [--evidence E] [--stage S] --task DIR | --file PATH
  gap_record.py plan HG-NNN --entry E<n> --task DIR | --file PATH
  gap_record.py fold --task DIR | --file PATH [--dry-run]
  gap_record.py status [--unplanned] [--json] --task DIR | --file PATH
  gap_record.py hook ... | --retract KEY --reason R   (retract a test-artefact hook-error row or jsonl key)
  gap_record.py add ... [--entry E<n>]   (the plan entry that will fix the row)

add creates the file on first use (row table and hook-error table headers),
gives the row the next HG id, inserts it after the last row of the row table and
prints the id. The fact cells of an existing row (every cell but the last, Status) are never rewritten.
hook appends one row to the hook-error table (guidance B6) and prints its Seq; the Seq rises.
scan-denies reads the `hook.deny` lines of a telemetry events file and, for each (hook, kind) with at least
N (default 3, the revisit trigger of the R1-laiathfixes-5 deferral) events in the task (--session) and no gap
row naming it (an `Evidence` cell holding `telemetry:hook.deny:<hook>:<kind>`), prints a proposal line; with --write it
appends one open row marked `auto-filled, unreviewed` (a human or the agent reviews it: a correct denial is closed by
`gap_record.py close`). It never blocks: an unreadable or absent events file, a bad line or a clean result exits 0.
close/block/plan change the Status cell of the named row in place and append no row: before the write the file is copied
to harness-gaps.md.bak, the new text goes to a temporary file in the same directory and replaces the file with os.replace,
so a failure leaves the original unchanged. The Status cell grammar (one line) is: `open` | `blocked: <trigger>` |
`closed: <evidence>` | `closed by <HG-id or commit>: <evidence>`, each optionally ending in ` [entry E<n>]`; the older values
`corrected-by HG-NNN`, `superseded-by HG-NNN` and `folded` stay valid. close and block also append one line (time, id,
new state, full evidence, stage) to harness-gap-status.log beside the file; the log is for audit and nothing reads it.
carry appends a row (Instruction `Carries: HG-NNN from FILE`). A file written before the in-place form holds
administrative rows (Instruction `Closes: HG-NNN [by X]`, `Blocked: HG-NNN trigger: T`, `Planned: HG-NNN entry: E<n>`)
and `Corrects:` rows; state is DERIVED from the Status cell and from those rows: CLOSED is final, BLOCKED beats OPEN, else
OPEN. `fold` copies the derived state of such a file into the Status cells (and marks each administrative row `folded`),
after writing harness-gaps.pre-fold.md; a second run changes nothing. `status --unplanned` lists the OPEN rows with no
entry id (`add --entry E<n>` stores `Entry: E<n>.` at the start of Observed) and exits 1 when any (the pause readiness
gate). `hook --retract <Seq|key>` appends a marker row to the hook-error table that retracts a test-artefact row.
hook-scan reads the keys of a hook-error jsonl log (`_hook_errors.py` records, field `key`) and reports (exit 1) each key
named in no row of the task's `## Hook errors` table; a `hook --retract` marker names its key, so it covers it. With --write it appends
one row per such key through the `hook` route (Decision = the record's mode, Effect `unreviewed: auto-filled ...`) and exits 0.
`check --coverage --log JSONL` adds the same test to `check`: a log key with no table row is a problem (exit 1).
check exits 0 when the file is clean (or absent: no gaps recorded), 1 with every
problem listed, and prints the row and root-cause counts. A fully valid later `Corrects: HG-NNN` row clears the
row-level problems of the row it names (reported as `corrected`); the correcting row's own problems stay.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

FILENAME = "harness-gaps.md"
GUIDE = "docs/harness/gap-recording-guidance.md"
CLAIM_AUDIT_NOTE = (
    "NOTE: claim-audit gap: consult docs/harness/claim-audit-hook-gate-mechanism.md (Consult rule); "
    'a doc defect is recorded with --cause "doc-defect: <section>" and corrected in the same change.'
)

FIELDS = ("Id", "Stage", "Area", "Severity", "Instruction", "Observed", "Evidence",
          "Cause", "Workaround", "Proposal", "Status")
HOOK_FIELDS = ("Seq", "Time", "Hook", "Tool and target", "Message (verbatim)", "Decision",
               "Effect on the work", "Logged at", "Gap row")
SEVERITIES = ("blocker", "workaround", "misleading", "cosmetic")
EMPTY = "-"

ROW_HEADER = "| " + " | ".join(FIELDS) + " |"
ROW_SEP = "|" + "|".join(" :-- " for _ in FIELDS) + "|"
HOOK_HEADER = "| " + " | ".join(HOOK_FIELDS) + " |"
HOOK_SEP = "|" + "|".join(" :-- " for _ in HOOK_FIELDS) + "|"

ID_RE = re.compile(r"^HG-(\d{3,})$")
SEEN_RE = re.compile(r"^Seen again: (HG-\d{3,}) at \S")
CORRECTS_RE = re.compile(r"^Corrects: (HG-\d{3,})\b")
# Status cell: one line; the optional ` [entry E<n>]` suffix is the plan entry written by `plan`.
STATUS_RE = re.compile(
    r"^(?:(?P<plain>open|folded)|corrected-by (?P<cor>HG-\d{3,})|superseded-by (?P<sup>HG-\d{3,})"
    r"|blocked: (?P<trigger>\S.*?)"
    r"|closed(?: by (?P<by>\S+))?: (?P<ev>\S.*?))"
    r"(?: \[entry (?P<entry>E\d+[a-z]?)\])?$")
STATUS_FORMS = ("open, `blocked: <trigger>`, `closed: <evidence>`, `closed by <HG-NNN|commit>: <evidence>` "
                "(each may end with ` [entry E<n>]`), `folded`, `corrected-by HG-<NNN>` or `superseded-by HG-<NNN>`")
EVIDENCE_MAX = 200
STATUS_LOG = "harness-gap-status.log"
CLOSES_RE = re.compile(r"^Closes: (HG-\d{3,})(?: by (\S+))?$")
BLOCKED_RE = re.compile(r"^Blocked: (HG-\d{3,}) trigger: (\S.*)$")
PLANNED_RE = re.compile(r"^Planned: (HG-\d{3,}) entry: (E\d+[a-z]?)$")
CARRIES_RE = re.compile(r"^Carries: (HG-\d{3,}) from (\S.*)$")
ENTRY_VAL_RE = re.compile(r"^E\d+[a-z]?$")
ENTRY_RE = re.compile(r"^(?:Corrects: HG-\d{3,}\. )?Entry: (E\d+[a-z]?)\.")
SRC_STATE_RE = re.compile(r"Source state: BLOCKED\((.*?)\)(?: \||\.|$)")
RC_RE = re.compile(r"^(RC-[A-Z]+):\s*(.*)$")

# Fields a `Seen again` row must fill; its other fields hold only what differs.
SEEN_REQUIRED = ("Id", "Stage", "Instruction", "Evidence", "Status")


class GapError(Exception):
    pass


def skeleton(task_name: str) -> str:
    return "\n".join([
        f"# Harness gaps: {task_name}",
        "",
        f"Row schema, evidence tags and self-audit: `{GUIDE}`. Facts are written by `gap_record.py`; status is updated in place by `gap_record.py close|block|plan`.",
        "",
        ROW_HEADER,
        ROW_SEP,
        "",
        "## Hook errors",
        "",
        HOOK_HEADER,
        HOOK_SEP,
        "",
    ])


def _cell(text: str) -> str:
    """One table cell: one line, `|` escaped, empty written as `-`."""
    text = " ".join(str(text).split())
    return text.replace("|", "\\|") if text else EMPTY


def split_row(line: str) -> list[str]:
    """Cells of a markdown table line; an escaped `\\|` stays inside its cell."""
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", body)]


def _norm(line: str) -> str:
    return " ".join(line.split())


def row_table(lines: list[str]):
    """(index of the row-table header, [(line index, cells)] of its rows) or (None, [])."""
    head = next((i for i, ln in enumerate(lines) if _norm(ln) == _norm(ROW_HEADER)), None)
    if head is None:
        return None, []
    rows = []
    i = head + 2
    while i < len(lines) and lines[i].lstrip().startswith("|"):
        rows.append((i, split_row(lines[i])))
        i += 1
    return head, rows


def _id_num(gid: str) -> int:
    m = ID_RE.match(gid)
    return int(m.group(1)) if m else -1


def _is_claim_audit_area(area: str | None) -> bool:
    """True when `area` names claim-audit or a claim-audit hook (B4 area values)."""
    norm = " ".join(str(area or "").split())
    return (
        norm == "claim-audit"
        or norm.startswith("other-hook:claim")
        or norm.startswith("other-hook:audit-recursion-guard")
    )


def add(path: Path, values: dict) -> str:
    fields = []
    if not values.get("seen_again"):  # a seen-again row carries no observed or instruction text of its own
        fields = [("observed", values.get("observed")), ("instruction", values.get("instruction"))]
    for name, text in fields:
        t = (text or "").strip()
        if not t or re.match(r"\$\d", t):
            raise GapError(f"--{name} is empty or an unfilled placeholder ({t[:20]!r}). "
                           f"Fix: pass the real text of the {name}.")
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = skeleton(path.parent.name)
    lines = text.split("\n")
    head, rows = row_table(lines)
    if head is None:
        raise GapError(f"{path}: no row-table header found; expected the line\n  {ROW_HEADER}\n"
                       f"Fix: restore the header (layout in {GUIDE} B3) or record in a new file.")
    known = {r[0] for _i, r in rows if r}
    for key in ("seen_again", "corrects"):
        ref = values.get(key)
        if ref and ref not in known:
            raise GapError(f"--{key.replace('_', '-')} {ref}: no such row in {path}. "
                           f"Fix: name an existing id (rows: {', '.join(sorted(known)) or 'none'}).")
    nums = [_id_num(r[0]) for _i, r in rows if r]
    gid = f"HG-{max(nums + [0]) + 1:03d}"
    observed = values.get("observed") or ""
    if values.get("entry"):
        if not ENTRY_VAL_RE.match(values["entry"]):
            raise GapError(f"--entry {values['entry']!r} is not of the form E<n> (for example E16 or E9b)")
        observed = f"Entry: {values['entry']}. {observed}".strip()
    if values.get("corrects"):
        observed = f"Corrects: {values['corrects']}. {observed}".strip()
    proposal = values.get("proposal") or ""
    if proposal and not proposal.startswith("proposal:"):
        proposal = f"proposal: {proposal}"
    if values.get("seen_again"):
        instruction = f"Seen again: {values['seen_again']} at {values['stage']}"
    else:
        instruction = values["instruction"]
    cells = {
        "Id": gid, "Stage": values["stage"], "Area": values.get("area") or "",
        "Severity": values.get("severity") or "", "Instruction": instruction,
        "Observed": observed, "Evidence": values["evidence"], "Cause": values.get("cause") or "",
        "Workaround": values.get("workaround") or "", "Proposal": proposal,
        "Status": values.get("status") or "open",
    }
    line = "| " + " | ".join(_cell(cells[f]) for f in FIELDS) + " |"
    at = (rows[-1][0] if rows else head + 1) + 1
    new_text = "\n".join(lines[:at] + [line] + lines[at:])
    path.write_text(new_text, encoding="utf-8")
    return gid


def add_hook(path: Path, values: dict) -> int:
    """Append one row to the hook-error table (guidance B6); returns its Seq."""
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = skeleton(path.parent.name)
    lines = text.split("\n")
    head = next((i for i, ln in enumerate(lines) if _norm(ln) == _norm(HOOK_HEADER)), None)
    if head is None:
        raise GapError(f"{path}: no hook-error table header found; expected the line\n  {HOOK_HEADER}\n"
                       f"Fix: restore the header ({GUIDE} B6).")
    end = head + 2
    seqs = []
    while end < len(lines) and lines[end].lstrip().startswith("|"):
        cells = split_row(lines[end])
        if cells and cells[0].isdigit():
            seqs.append(int(cells[0]))
        end += 1
    seq = max(seqs + [0]) + 1
    cells = [str(seq)] + [values[k] for k in ("time", "hook", "target", "message", "decision",
                                              "effect", "logged_at", "gap_row")]
    line = "| " + " | ".join(_cell(c) for c in cells) + " |"
    path.write_text("\n".join(lines[:end] + [line] + lines[end:]), encoding="utf-8")
    return seq


def _admin_cells(stage: str, instruction: str, evidence: str, observed: str = "") -> dict:
    return {"Stage": stage, "Area": "", "Severity": "", "Instruction": instruction, "Observed": observed,
            "Evidence": evidence, "Cause": "", "Workaround": "", "Proposal": "", "Status": "open"}


def _append_row(path: Path, cells: dict) -> str:
    """Insert one row (`cells` holds every field but Id) after the last row; returns the new id."""
    if not path.exists():
        raise GapError(f"{path}: no gap file. Fix: record the first row with `add`.")
    lines = path.read_text(encoding="utf-8").split("\n")
    head, rows = row_table(lines)
    if head is None:
        raise GapError(f"{path}: no row-table header found; expected the line\n  {ROW_HEADER}\n"
                       f"Fix: restore the header (layout in {GUIDE} B3).")
    nums = [_id_num(r[0]) for _i, r in rows if r]
    gid = f"HG-{max(nums + [0]) + 1:03d}"
    full = dict(cells, Id=gid)
    line = "| " + " | ".join(_cell(full[f]) for f in FIELDS) + " |"
    at = (rows[-1][0] if rows else head + 1) + 1
    path.write_text("\n".join(lines[:at] + [line] + lines[at:]), encoding="utf-8")
    return gid


def _kind_of(row: dict):
    """(kind, target, extra) of one parsed row: closes|blocked|carries|seen|corrects|full."""
    ins, obs = row["Instruction"], row["Observed"]
    for kind, rx in (("closes", CLOSES_RE), ("blocked", BLOCKED_RE), ("carries", CARRIES_RE), ("planned", PLANNED_RE)):
        m = rx.match(ins)
        if m:
            return kind, m.group(1), m.group(2)
    m = SEEN_RE.match(ins)
    if m:
        return "seen", m.group(1), None
    m = CORRECTS_RE.match(obs)
    if m:
        return "corrects", m.group(1), None
    return "full", None, None


def parse_status(text: str):
    """Match of the Status-cell grammar (STATUS_RE) or None. A blank cell reads as `open`."""
    return STATUS_RE.match(text if text not in ("", EMPTY) else "open")


def derive(rows) -> list[dict]:
    """Derived state of every well-formed row, in file order. rows: [(line index, cells)].
    state: OPEN | CLOSED | BLOCKED | - (administrative rows: closes, blocked, seen, corrects, planned).
    A row's own Status cell is read first; the legacy administrative rows (`Closes:`, `Blocked:`, `Planned:`,
    `Corrects:`, a carried row's `Source state: BLOCKED`) are applied on top, so a file not yet folded reads as before."""
    recs: list[dict] = []
    by_id: dict[str, dict] = {}
    for _idx, cells in rows:
        if len(cells) != len(FIELDS):
            continue
        row = dict(zip(FIELDS, cells))
        kind, target, extra = _kind_of(row)
        em = ENTRY_RE.match(row["Observed"])
        st = STATUS_RE.match(row["Status"])
        rec = {"id": row["Id"], "kind": kind, "target": target,
               "entry": (st.group("entry") if st else None) or (em.group(1) if em else None),
               "state": "OPEN", "trigger": None, "closed_by": None}
        if st:
            if st.group("cor") or st.group("sup"):
                rec["state"], rec["closed_by"] = "CLOSED", st.group("cor") or st.group("sup")
            elif st.group("ev"):
                rec["state"], rec["closed_by"] = "CLOSED", st.group("by")
            elif st.group("trigger"):
                rec["state"], rec["trigger"] = "BLOCKED", st.group("trigger")
        if kind == "carries":
            sm = SRC_STATE_RE.search(row["Observed"])
            if sm and rec["state"] == "OPEN":
                rec["state"], rec["trigger"] = "BLOCKED", sm.group(1)
        recs.append(rec)
        by_id[rec["id"]] = rec
        t = by_id.get(target) if target else None
        if kind == "planned" and t is not None:
            t["entry"] = t["entry"] or extra
        if kind in ("closes", "corrects") and t is not None:
            t["state"], t["trigger"], t["closed_by"] = "CLOSED", None, rec["id"]
        elif kind == "blocked" and t is not None and t["state"] != "CLOSED":
            t["state"], t["trigger"] = "BLOCKED", extra
    for rec in recs:
        if rec["kind"] in ("closes", "blocked", "seen", "corrects", "planned"):
            rec["state"] = "-"
    return recs


def summarize(recs: list[dict]) -> dict:
    real = [r for r in recs if r["state"] != "-"]
    unplanned = [r["id"] for r in real if r["state"] == "OPEN" and not r["entry"]]
    return {"rows": len(recs), "with_entry": sum(1 for r in real if r["entry"]),
            "closed": sum(1 for r in real if r["state"] == "CLOSED"),
            "blocked": sum(1 for r in real if r["state"] == "BLOCKED"),
            "open": sum(1 for r in real if r["state"] == "OPEN"),
            "unplanned": unplanned}


def _state_text(r: dict) -> str:
    return f"BLOCKED({r['trigger']})" if r["state"] == "BLOCKED" else r["state"]


def _read_lines(path: Path) -> list[str]:
    return path.read_bytes().decode("utf-8").split("\n")


def _load_derived(path: Path):
    if not path.exists():
        raise GapError(f"{path}: no gap file (nothing recorded)")
    lines = _read_lines(path)
    head, rows = row_table(lines)
    if head is None:
        raise GapError(f"{path}: no row-table header found ({GUIDE} B3)")
    return derive(rows)


def _target(path: Path, hid: str, verb: str):
    """(lines, line index, derived record) of the row `hid` (the last row with that id); GapError when absent."""
    if not ID_RE.match(hid):
        raise GapError(f"{hid!r} is not of the form HG-<NNN>")
    if not path.exists():
        raise GapError(f"{path}: no gap file (nothing recorded)")
    lines = _read_lines(path)
    head, rows = row_table(lines)
    if head is None:
        raise GapError(f"{path}: no row-table header found ({GUIDE} B3)")
    well = [(i, c) for i, c in rows if len(c) == len(FIELDS)]
    recs = derive(rows)
    hits = [(i, r) for (i, _c), r in zip(well, recs) if r["id"] == hid]
    if not hits:
        ids = sorted({r["id"] for r in recs})
        raise GapError(f"{verb} {hid}: no such row in {path}. Fix: name an id of this file "
                       f"(rows: {', '.join(ids) or 'none'}); for a row of another task use `carry {hid} --from <task>` first.")
    return lines, hits[-1][0], hits[-1][1]


def _cut(text: str, limit: int = EVIDENCE_MAX) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def _with_status(line: str, status: str) -> str:
    """`line` with its last cell (Status) replaced by `status`; every other byte of the line stays."""
    body = line.rstrip()
    tail = line[len(body):]
    if not body.endswith("|") or body.endswith("\\|"):
        raise GapError(f"row line does not end in a table cell: {line[:60]!r}")
    body = body[:-1]
    cuts = list(re.finditer(r"(?<!\\)\|", body))
    if not cuts:
        raise GapError(f"row line has no cell separator: {line[:60]!r}")
    return body[:cuts[-1].end()] + " " + _cell(status) + " |" + tail


def _write_in_place(path: Path, lines: list[str]) -> None:
    """Replace `path` by `lines` joined: copy to `<name>.bak`, write a temporary file beside it, `os.replace` it.
    A failure leaves `path` as it was."""
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        shutil.copyfile(path, path.with_name(path.name + ".bak"))
        tmp.write_bytes("\n".join(lines).encode("utf-8"))
        shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except Exception as e:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise GapError(f"{path}: the status write failed ({type(e).__name__}: {e}); the file is unchanged.") from e


def _set_status(path: Path, lines: list[str], idx: int, status: str) -> None:
    out = list(lines)
    out[idx] = _with_status(lines[idx], status)
    _write_in_place(path, out)


def _cell_entry(lines: list[str], idx: int):
    """Entry id held in the Status cell suffix of the row at line `idx`, else None."""
    cells = split_row(lines[idx])
    st = STATUS_RE.match(cells[-1]) if cells else None
    return st.group("entry") if st else None


def _log_status(path: Path, hid: str, state: str, evidence: str, stage: str) -> None:
    """One audit line in `<task dir>/harness-gap-status.log`; nothing reads it, so a failure only warns."""
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fields = [now, hid, state, evidence, stage]
    try:
        with (path.parent / STATUS_LOG).open("a", encoding="utf-8") as f:
            f.write("\t".join(" ".join(str(x).split()) for x in fields) + "\n")
    except OSError as e:
        print(f"gap_record.py: warning: cannot append to {STATUS_LOG}: {e}", file=sys.stderr)


def _suffix(entry) -> str:
    return f" [entry {entry}]" if entry else ""


def close_row(path: Path, hid: str, evidence: str, by: str = "", stage: str = "closure") -> str:
    """Set the Status cell of `hid` to `closed[ by X]: <evidence>`; returns the new Status text."""
    lines, idx, t = _target(path, hid, "close")
    if t["state"] == "CLOSED":
        raise GapError(f"close {hid}: already closed" + (f" (by {t['closed_by']})." if t["closed_by"] else "."))
    if by and (by != by.strip() or len(by.split()) != 1):
        raise GapError(f"close --by {by!r}: must be one token (an HG id or a commit sha); a value with spaces writes a Status cell `check` rejects.")
    if by and ID_RE.match(by):
        _target(path, by, "close --by")
    full = " ".join(str(evidence).split())
    if not full:
        raise GapError("close: --evidence must not be empty")
    status = (f"closed by {by}: " if by else "closed: ") + _cut(full) + _suffix(_cell_entry(lines, idx))
    _set_status(path, lines, idx, status)
    _log_status(path, hid, "CLOSED" + (f" by {by}" if by else ""), full, stage)
    return status


GENERIC_DEPENDENCY = {"none", "n/a", "na", "tbd", "later", "unknown", "blocked", "pending", "external", "dependency",
                      "waiting", "todo", "other", "misc", "various", "needs work", "not now", "no time"}
BLOCK_REMEDY = ("a row that can be fixed is not blocked: fix it and run `close <HG-NNN> --evidence <what fixed it>`, or "
                "record the correction with `add --corrects <HG-NNN>`.")


def _check_dependency(dep: str, path: Path, hid: str, recs: list) -> str:
    """Normalized `--depends-on` of a block, or GapError. Accepted: another open row of this file (HG-NNN), an existing
    path (a task dir included), a commit that exists in the repository, or `external: <a condition of at least three words>`."""
    dep = " ".join(str(dep or "").split())
    why = ("block: --depends-on must name what the row waits for: another open row (HG-NNN), an existing path or task dir, "
           "a commit, or `external: <condition in at least three words>`. " + BLOCK_REMEDY)
    if not dep or dep.lower().rstrip(".") in GENERIC_DEPENDENCY:
        raise GapError(why)
    if ID_RE.match(dep):
        other = [r for r in recs if r["id"] == dep]
        if dep == hid or not other or other[-1]["state"] == "CLOSED":
            raise GapError(f"block {hid}: --depends-on {dep} is not another open row of {path}. " + BLOCK_REMEDY)
        return dep
    if os.path.exists(dep):
        return dep
    if re.fullmatch(r"[0-9a-f]{7,40}", dep):
        import subprocess
        try:
            ok = subprocess.run(["git", "cat-file", "-e", dep + "^{commit}"], cwd=str(path.resolve().parent),
                                capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        if ok:
            return dep
        raise GapError(f"block {hid}: --depends-on {dep} is not a commit of this repository. " + BLOCK_REMEDY)
    m = re.fullmatch(r"external:\s*(\S.*)", dep, re.I)
    if m:
        words = re.findall(r"[A-Za-z0-9_./-]+", m.group(1))
        if len(words) >= 3 and not all(w.lower() in GENERIC_DEPENDENCY for w in words):
            return dep
    raise GapError(why)


def block_row(path: Path, hid: str, trigger: str, evidence: str, stage: str = "blocked", depends_on: str = "") -> str:
    """Set the Status cell of `hid` to `blocked: <trigger>`; the evidence and the stated dependency go to the sidecar log.
    A block needs a real dependency (`_check_dependency`): the pause gate counts a blocked row as handled, so a row
    that merely waits for nobody is closed or corrected instead. Returns the Status text."""
    lines, idx, t = _target(path, hid, "block")
    if t["state"] == "CLOSED":
        raise GapError(f"block {hid}: already closed" + (f" (by {t['closed_by']})." if t["closed_by"] else "."))
    trigger = " ".join(trigger.split())
    if not trigger:
        raise GapError("block: --trigger must name the revisit trigger")
    full = " ".join(str(evidence).split())
    if not full:
        raise GapError("block: --evidence must not be empty")
    dep = _check_dependency(depends_on, path, hid, derive(row_table(lines)[1]))
    status = f"blocked: {trigger}" + _suffix(_cell_entry(lines, idx))
    _set_status(path, lines, idx, status)
    _log_status(path, hid, f"BLOCKED({trigger})", f"depends-on: {dep}; {full}", stage)
    return status


def plan_row(path: Path, hid: str, entry: str, evidence: str = "", stage: str = "planning") -> str:
    """Append ` [entry E<n>]` to the Status cell of `hid`; returns the Status text. A row that already has this entry
    (Status suffix, an `Entry:` prefix in Observed, or a legacy `Planned:` row) is left unchanged."""
    if not ENTRY_VAL_RE.match(entry):
        raise GapError(f"--entry {entry!r} is not of the form E<n>")
    lines, idx, t = _target(path, hid, "plan")
    if t["state"] == "CLOSED":
        raise GapError(f"plan {hid}: already closed" + (f" (by {t['closed_by']})." if t["closed_by"] else "."))
    cells = split_row(lines[idx])
    if t["entry"] == entry:
        return cells[-1]  # idempotent: the row already has this entry; write nothing
    if t["entry"]:
        raise GapError(f"plan {hid}: already planned under entry {t['entry']}; a second entry would be ignored. "
                       "Fix: keep the existing entry, or close the row and record a new one.")
    status = ("open" if cells[-1] in ("", EMPTY) else cells[-1]) + _suffix(entry)
    _set_status(path, lines, idx, status)
    return status


FOLD_BUCKETS = ("closed", "blocked", "open", "folded")


def fold(path: Path, dry_run: bool = False) -> dict:
    """Copy the derived state of every legacy row into its Status cell and mark each `Closes:`/`Blocked:`/`Planned:`
    administrative row `folded`. Changes no other cell and deletes no row. Returns {bucket: rows changed} (closed,
    blocked, open = entry only, folded = administrative rows). Writes `<stem>.pre-fold<suffix>` first; refuses when it
    exists and there is something to fold. Idempotent: a folded file changes nothing and writes nothing."""
    if not path.exists():
        raise GapError(f"{path}: no gap file (nothing to fold)")
    lines = _read_lines(path)
    head, rows = row_table(lines)
    if head is None:
        raise GapError(f"{path}: no row-table header found ({GUIDE} B3)")
    well = [(i, c) for i, c in rows if len(c) == len(FIELDS)]
    recs = derive(rows)
    closer = {}  # id of a Closes/Corrects row -> its text for the closed cell
    for (_i, cells), rec in zip(well, recs):
        row = dict(zip(FIELDS, cells))
        if rec["kind"] == "closes":
            by = CLOSES_RE.match(row["Instruction"]).group(2)
            closer[rec["id"]] = _cut(row["Evidence"] + (f" (by {by})" if by else ""))
        elif rec["kind"] == "corrects":
            closer[rec["id"]] = f"corrected by {rec['id']}"
    changes: dict[int, str] = {}
    counts = dict.fromkeys(FOLD_BUCKETS, 0)
    for (idx, cells), rec in zip(well, recs):
        row = dict(zip(FIELDS, cells))
        cur = parse_status(row["Status"])
        if rec["kind"] in ("closes", "blocked", "planned"):
            if not (cur and cur.group("plain") == "folded"):
                changes[idx], counts["folded"] = "folded", counts["folded"] + 1
            continue
        if rec["state"] == "-" or not cur or cur.group("plain") == "folded":
            continue  # administrative, or a cell `check` reports: left alone
        in_cell = cur.group("entry")
        legacy_entry = rec["entry"] if (rec["entry"] and not in_cell and not ENTRY_RE.match(row["Observed"])) else None
        if cur.group("plain") == "open":
            if rec["state"] == "CLOSED":
                bucket, base = "closed", f"closed by {rec['closed_by']}: {closer.get(rec['closed_by'], 'closed')}"
            elif rec["state"] == "BLOCKED":
                bucket, base = "blocked", f"blocked: {rec['trigger']}"
            else:
                bucket, base = "open", "open"
            if bucket == "open" and not legacy_entry:
                continue
            changes[idx] = base + _suffix(in_cell or legacy_entry)
            counts[bucket] += 1
        elif legacy_entry:  # already closed/blocked in the cell: only the plan entry is missing
            changes[idx] = row["Status"] + _suffix(legacy_entry)
            counts["closed" if rec["state"] == "CLOSED" else "blocked"] += 1
    if changes and not dry_run:
        pre = path.with_name(path.stem + ".pre-fold" + path.suffix)
        if pre.exists():
            raise GapError(f"fold: {pre} exists; refusing to overwrite the copy of the file before an earlier fold. "
                           "Fix: move or remove it after checking that the earlier fold is intact.")
        shutil.copyfile(path, pre)
        out = list(lines)
        for idx, status in changes.items():
            out[idx] = _with_status(lines[idx], status)
        _write_in_place(path, out)
    return counts


def carry_row(path: Path, hid: str, src: Path, entry: str = "", evidence: str = "", stage: str = "carry") -> str:
    if not ID_RE.match(hid):
        raise GapError(f"{hid!r} is not of the form HG-<NNN>")
    if entry and not ENTRY_VAL_RE.match(entry):
        raise GapError(f"--entry {entry!r} is not of the form E<n>")
    if src.is_dir():
        src = src / FILENAME
    if not src.is_file():
        raise GapError(f"carry --from {src}: no such gap file")
    lines = src.read_text(encoding="utf-8").split("\n")
    _h, srows = row_table(lines)
    hit = next((c for _i, c in srows if len(c) == len(FIELDS) and c[0] == hid), None)
    if hit is None:
        raise GapError(f"carry {hid}: no such row in {src}")
    srow = dict(zip(FIELDS, hit))
    state = next(r for r in derive(srows) if r["id"] == hid)
    obs = f"Source state: {_state_text(state)}." if state["state"] != "BLOCKED" else f"Source state: BLOCKED({state['trigger']})."
    obs += f" Source: {srow['Instruction'][:160]}"
    if entry:
        obs = f"Entry: {entry}. {obs}"
    cells = _admin_cells(stage, f"Carries: {hid} from {src}", evidence or f"L {src} {hid}", obs)
    for f in ("Area", "Severity"):
        if srow[f] not in ("", EMPTY) and (f != "Severity" or srow[f] in SEVERITIES):
            cells[f] = srow[f]
    return _append_row(path, cells)


def retract_hook(path: Path, key: str, reason: str, logged_at: str = "") -> list[int]:
    """Append retract marker rows to the hook-error table; returns their Seqs. `key` is a Seq of an existing
    row, or free text naming a log key (a stray jsonl row the table never held)."""
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    target = f"retract Seq {key}" if key.isdigit() else f"retract key {key}"
    if key.isdigit():
        lines = path.read_text(encoding="utf-8").split("\n") if path.exists() else []
        seqs = [split_row(ln)[0] for ln in lines
                if ln.lstrip().startswith("|") and split_row(ln) and split_row(ln)[0].isdigit()]
        if key not in seqs:
            raise GapError(f"--retract {key}: no hook-error row with that Seq in {path} (Seqs: {', '.join(seqs) or 'none'})")
    return [add_hook(path, dict(time=now, hook="gap_record.retract", target=target, message=reason,
                                decision="retracted",
                                effect="test artefact: not a real hook error; the earlier row stays",
                                logged_at=logged_at or "gap_record.py hook --retract", gap_row="none"))]


def _hook_table_text(path: Path) -> str:
    """Text of the rows of the `## Hook errors` table of `path` ('' when the file or the table is absent)."""
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8").split("\n")
    head = next((i for i, ln in enumerate(lines) if _norm(ln) == _norm(HOOK_HEADER)), None)
    if head is None:
        return ""
    out, i = [], head + 2
    while i < len(lines) and lines[i].lstrip().startswith("|"):
        out.append(lines[i])
        i += 1
    return "\n".join(out)


UNREVIEWED_PREFIX = "unreviewed:"


def unreviewed_hook_rows(path: Path) -> list[dict]:
    """Hook-error rows still open for review: Effect starts `unreviewed:` (written by `hook-scan --write`), `Gap row` is
    `none`/blank, and no retract marker row names the row's Seq or its `[key=<key>` token. [{seq, key, hook}] in table order."""
    out: list[dict] = []
    retracted: set[str] = set()
    for ln in _hook_table_text(path).split("\n"):
        cells = split_row(ln) if ln.strip() else []
        if len(cells) != len(HOOK_FIELDS) or not cells[0].isdigit():
            continue
        m = re.match(r"^retract (?:Seq|key) (\S+)", cells[3])
        if m and cells[5] == "retracted":
            retracted.add(m.group(1))
            continue
        km = re.search(r"\[key=(\S+?) n=\d+\]", cells[4])
        out.append({"seq": cells[0], "key": km.group(1) if km else "", "hook": cells[2],
                    "open": cells[6].startswith(UNREVIEWED_PREFIX) and cells[8] in ("none", "", EMPTY)})
    return [{k: v for k, v in r.items() if k != "open"} for r in out
            if r["open"] and r["seq"] not in retracted and r["key"] not in retracted]


def read_log_keys(log: Path) -> dict[str, dict]:
    """{key: first record (with `n` = records of that key)} of a hook-error jsonl log, in file order. An absent log gives {};
    a line that is not a JSON object with a string `key` is skipped; an unreadable log raises OSError."""
    import json
    keys: dict[str, dict] = {}
    if not log.exists():
        return keys
    for line in log.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        key = rec.get("key") if isinstance(rec, dict) else None
        if not isinstance(key, str) or not key:
            continue
        if key in keys:
            keys[key]["n"] += 1
        else:
            keys[key] = dict(rec, n=1)
    return keys


def uncovered_hook_keys(log: Path, gap: Path) -> list[tuple[str, dict]]:
    """[(key, record)] of the log keys named in no row of the gap file's hook-error table (a retract marker names its key)."""
    table = _hook_table_text(gap)
    # whole-token match: a key that is only the prefix or the tail of a longer token (`hook:x:unknown` inside `hook:x:unknown2`
    # or `xhook:x:unknown`) does not cover it
    return [(k, r) for k, r in read_log_keys(log).items()
            if not re.search(r"(?<![\w:-])" + re.escape(k) + r"(?![\w:-])", table)]


def hook_scan(log: Path, gap: Path, write: bool = False):
    """(uncovered keys, written Seqs): with `write` one row per uncovered key through `add_hook`."""
    miss = uncovered_hook_keys(log, gap)
    seqs = []
    if write:
        for key, rec in miss:
            seqs.append(add_hook(gap, dict(
                time=str(rec.get("ts") or "unknown"), hook=str(rec.get("hook") or "unknown"),
                target=str(rec.get('tool') or rec.get('event') or 'unknown'),
                message=f"{rec.get('exc_type')}: {str(rec.get('msg'))[:300]} [key={key} n={rec['n']}]",
                decision=str(rec.get("mode") or "unknown"),
                effect="unreviewed: auto-filled from the hook-error log; review it or retract it (hook --retract)",
                logged_at=str(log), gap_row="none")))
    return [k for k, _r in miss], seqs


DENY_TRIGGER = 3


def _task_created_epoch(gap: Path) -> float | None:
    """Epoch seconds of sibling `<task>/task.json` `createdTs`, or None when absent or unreadable."""
    import json
    from datetime import datetime, timezone
    tjson = gap.parent / "task.json"
    if not tjson.is_file():
        return None
    try:
        meta = json.loads(tjson.read_text(encoding="utf-8", errors="replace"))
        raw_ts = meta.get("createdTs") if isinstance(meta, dict) else None
        if not isinstance(raw_ts, str) or not raw_ts.strip():
            return None
        s = raw_ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (OSError, ValueError, TypeError):
        return None


def scan_denies(events: Path, gap: Path, session: str = "", minimum: int = DENY_TRIGGER, write: bool = False):
    """(proposals, written ids): one proposal per (hook, kind) with >= `minimum` `hook.deny` events and no gap row
    tagged for it. Events predating sibling `task.json` `createdTs` (earlier epic stages in the same session) and
    normal step-1 `(claims-registered)` replies are ignored. Fails open."""
    import json
    counts: dict[tuple[str, str], list[str]] = {}
    created_epoch = _task_created_epoch(gap)
    try:
        raw = events.read_text(encoding="utf-8", errors="replace").split("\n")
    except OSError:
        return [], []
    for line in raw:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict) or ev.get("event_name") != "hook.deny":
            continue
        if session and ev.get("session_id") != session:
            continue
        ts = ev.get("timestamp")
        if created_epoch is not None and isinstance(ts, (int, float)) and not isinstance(ts, bool) and ts < created_epoch:
            continue
        key = (str(ev.get("hook", "")), str(ev.get("kind", "")))
        reason_str = str(ev.get("reason", ""))
        if key == ("claim-author-register-gate", "block") and "(claims-registered)" in reason_str:
            continue
        if key[0]:
            counts.setdefault(key, []).append(reason_str)
    text = gap.read_text(encoding="utf-8") if gap.exists() else ""
    proposals, written = [], []
    for (hook, kind), reasons in sorted(counts.items()):
        tag = f"telemetry:hook.deny:{hook}:{kind}"
        if len(reasons) < minimum or tag in text:
            continue
        proposals.append(f"{tag} x{len(reasons)}")
        if write:
            gid = add(gap, dict(
                stage="hook denials", area="hook", severity="misleading",
                instruction=f"none: auto-filled, unreviewed ({hook} {kind})",
                observed=f"{len(reasons)} hook.deny events of {hook} kind {kind}; first reason: {reasons[0]}",
                evidence=tag, cause="unreviewed: auto-filled from telemetry, review whether the denial was correct",
                workaround="none recorded", proposal="review the denials; close this row as a correct denial or fix the hook",
                status="open"))
            written.append(gid)
            text = gap.read_text(encoding="utf-8")
    return proposals, written


def check(path: Path, log: Path | None = None) -> tuple[list[str], list[str]]:
    """(problems, report lines) for the gap file at `path`; with `log`, a hook-error log key that no row of the hook-error
    table names is also a problem (check --coverage)."""
    problems, report = _check_file(path)
    if log is not None:
        try:
            miss = uncovered_hook_keys(log, path)
        except OSError as e:
            return problems + [f"coverage: cannot read hook-error log {log}: {e}"], report
        problems += [f"coverage: hook-error key {k} (log {log}) has no row in the `## Hook errors` table. "
                     f"Fix: `gap_record.py hook-scan --log {log} --write`" for k, _r in miss]
        report.append(f"hook-error keys: {len(read_log_keys(log))}, uncovered {len(miss)}")
    return problems, report


def _check_file(path: Path) -> tuple[list[str], list[str]]:
    if not path.exists():
        return [], [f"{path}: no gaps recorded (file absent)"]
    lines = path.read_text(encoding="utf-8").split("\n")
    problems: list[str] = []
    head, rows = row_table(lines)
    if head is None:
        return [f"header: row-table header missing; expected `{ROW_HEADER}` ({GUIDE} B3)"], []
    if head + 1 >= len(lines) or not re.fullmatch(r"\|(\s*:?-+:?\s*\|)+", lines[head + 1].strip()):
        problems.append(f"line {head + 2}: row-table separator line missing under the header")
    if not any(_norm(ln) == _norm(HOOK_HEADER) for ln in lines):
        problems.append(f"header: hook-error table header missing; expected `{HOOK_HEADER}` ({GUIDE} B6)")

    seen_ids: list[str] = []
    refs: list[tuple[int, str, str]] = []  # (line no, kind, referenced id)
    row_problems: list[tuple[int, str, list[str]]] = []  # (line no, id, problems of that row)
    corrections: list[tuple[int, str]] = []  # (line no of a Corrects row, id it corrects)
    extra_known: set[str] = set()
    last = 0
    for idx, cells in rows:
        ln = idx + 1
        rp: list[str] = []
        if len(cells) != len(FIELDS):
            rp.append(f"line {ln}: {len(cells)} cells, expected {len(FIELDS)} ({', '.join(FIELDS)})")
            if cells and ID_RE.match(cells[0]):
                extra_known.add(cells[0])
            row_problems.append((ln, cells[0] if cells else "", rp))
            continue
        row = dict(zip(FIELDS, cells))
        gid = row["Id"]
        num = _id_num(gid)
        if num < 0:
            rp.append(f"line {ln}: id {gid!r} is not of the form HG-<NNN>")
        elif gid in seen_ids:
            rp.append(f"line {ln}: duplicate id {gid}")
        elif num <= last:
            rp.append(f"line {ln}: id {gid} does not rise (previous HG-{last:03d})")
        if num >= 0:
            last = max(last, num)
        seen_ids.append(gid)
        m = SEEN_RE.match(row["Instruction"])
        kind, ktarget, kextra = _kind_of(row)
        required = SEEN_REQUIRED if (m or kind in ("closes", "blocked", "carries", "planned")) else FIELDS
        if m:
            refs.append((ln, "Seen again", m.group(1)))
        if kind in ("closes", "blocked", "planned"):
            refs.append((ln, kind.capitalize(), ktarget))
            if num >= 0 and _id_num(ktarget) >= num:
                rp.append(f"line {ln}: {gid} {kind} {ktarget}, which is not an earlier row")
            if kind == "closes" and kextra and ID_RE.match(kextra):
                refs.append((ln, "Closes by", kextra))
        elif kind == "full" and re.match(r"^(Closes|Blocked|Carries|Planned):", row["Instruction"]):
            rp.append(f"line {ln}: {gid} instruction {row['Instruction'][:40]!r} is not of the form "
                      "`Closes: HG-<NNN> [by X]`, `Blocked: HG-<NNN> trigger: <T>`, `Planned: HG-<NNN> entry: E<n>` or `Carries: HG-<NNN> from <file>`")
        if row["Observed"].startswith("Entry:") or re.match(r"^Corrects: HG-\d{3,}\. Entry:", row["Observed"]):
            if not ENTRY_RE.match(row["Observed"]):
                rp.append(f"line {ln}: {gid} `Entry:` is not followed by an id of the form E<n> and a period")
        missing = [f for f in required if row[f] in ("", EMPTY)]
        if missing:
            rp.append(f"line {ln}: {gid} missing required field(s): {', '.join(missing)}")
        if row["Severity"] not in ("", EMPTY) and row["Severity"] not in SEVERITIES:
            rp.append(f"line {ln}: {gid} severity {row['Severity']!r} is not one of {', '.join(SEVERITIES)}")
        st = STATUS_RE.match(row["Status"])
        if row["Status"] not in ("", EMPTY) and not st:
            rp.append(f"line {ln}: {gid} status {row['Status']!r} is not {STATUS_FORMS}")
        elif st:
            ref = st.group("cor") or st.group("sup") or (st.group("by") if st.group("by") and ID_RE.match(st.group("by")) else None)
            if ref:
                refs.append((ln, "Status", ref))
        if not m and row["Proposal"] not in ("", EMPTY) and not row["Proposal"].startswith("proposal:"):
            rp.append(f"line {ln}: {gid} proposal does not start with `proposal:`")
        c = CORRECTS_RE.match(row["Observed"])
        if c:
            refs.append((ln, "Corrects", c.group(1)))
            corrections.append((ln, c.group(1)))
        row_problems.append((ln, gid, rp))
    # A fully valid `Corrects: <id>` row clears the row-level problems of the earlier row it names
    # (guidance B2 item 2: facts are corrected by a later row). The correcting row's own problems stay.
    own_ok = {ln: not rp for ln, _gid, rp in row_problems}
    corrected: list[str] = []
    cleared: set[int] = set()
    for cln, target in corrections:
        if not own_ok.get(cln):
            continue
        for ln, gid, rp in row_problems:
            if gid == target and ln < cln and rp:
                cleared.add(ln)
                if target not in corrected:
                    corrected.append(target)
    for ln, _gid, rp in row_problems:
        if ln not in cleared:
            problems.extend(rp)
    known = set(seen_ids) | extra_known
    for ln, kind, ref in refs:
        if ref not in known:
            problems.append(f"line {ln}: {kind} names {ref}, which is no row of this file")

    causes = {}
    for ln in lines:
        m = RC_RE.match(ln.strip())
        if m:
            causes[m.group(1)] = re.findall(r"HG-\d{3,}", m.group(2))
    grouped = {g for ids in causes.values() for g in ids}
    for rc, ids in causes.items():
        for g in ids:
            if g not in known:
                problems.append(f"{rc}: names {g}, which is no row of this file")
    report = [f"rows: {len(rows)}", f"root causes: {len(causes)}"]
    cov = summarize(derive(rows))
    report.append(f"coverage: rows {cov['rows']}, with entry {cov['with_entry']}, closed {cov['closed']}, "
                  f"blocked {cov['blocked']}, unplanned {len(cov['unplanned'])}")
    unrev = unreviewed_hook_rows(path)
    if unrev:
        report.append(f"unreviewed hook-error rows (open until given a gap row or retracted): {len(unrev)} "
                      f"(Seq {', '.join(r['seq'] for r in unrev)})")
    if corrected:
        report.append(f"corrected (problems cleared by a valid Corrects row): {', '.join(corrected)}")
    ungrouped = [g for g in seen_ids if g not in grouped and ID_RE.match(g)]
    if ungrouped and causes:
        report.append(f"rows in no RC- line: {', '.join(ungrouped)}")
    return problems, report


def _resolve(a, allow_missing_task: bool = False) -> Path:
    files = [v for v in (getattr(a, "file", None), getattr(a, "top_file", None), getattr(a, "pos_file", None)) if v]
    if len({Path(v) for v in files}) > 1:
        raise GapError(f"conflicting file paths ({', '.join(files)}); pass only one --file or positional file")
    tasks = [v for v in (getattr(a, "task", None), getattr(a, "top_task", None)) if v]
    if len({Path(v) for v in tasks}) > 1:
        raise GapError(f"conflicting task folders ({', '.join(tasks)}); pass only one --task")
    f = files[0] if files else None
    t = tasks[0] if tasks else None
    if f and t:
        raise GapError("pass either --task <task dir> or --file <gap file>, not both")
    if f:
        return Path(f)
    if t:
        if not allow_missing_task and not Path(t).is_dir():
            raise GapError(f"no task folder {t}. Fix: create the task first, or pass --file <gap file> to "
                           "record into a file outside a task folder.")
        return Path(t) / FILENAME
    raise GapError("pass --task <task dir> or --file <gap file>")


def _status(path: Path, unplanned: bool, as_json: bool) -> int:
    recs = _load_derived(path)
    cov = summarize(recs)
    unrev = unreviewed_hook_rows(path)
    if as_json:
        import json
        print(json.dumps({"file": str(path), "rows": recs, "counts": {k: v for k, v in cov.items() if k != "unplanned"},
                          "unplanned": cov["unplanned"], "unreviewed_hook_rows": unrev}, indent=1))
    else:
        shown = [r for r in recs if r["state"] != "-"]
        if unplanned:
            shown = [r for r in shown if r["id"] in cov["unplanned"]]
        for r in shown:
            print(f"{r['id']} {_state_text(r)}" + (f" entry={r['entry']}" if r["entry"] else "")
                  + (f" closed-by={r['closed_by']}" if r["closed_by"] else ""))
        if not unplanned:
            for r in unrev:
                print(f"hook-error Seq {r['seq']} OPEN (unreviewed" + (f", key {r['key']}" if r["key"] else "") + ")")
        print(f"coverage: rows {cov['rows']}, with entry {cov['with_entry']}, closed {cov['closed']}, "
              f"blocked {cov['blocked']}, open {cov['open']}, unplanned {len(cov['unplanned'])}"
              + (f", unreviewed hook-error rows {len(unrev)}" if unrev else ""))
    if unplanned and cov["unplanned"]:
        print(f"UNPLANNED {len(cov['unplanned'])} row(s) with no entry id, closure or blocked trigger: "
              f"{', '.join(cov['unplanned'])}. Fix: update each row: "
              "`gap_record.py plan <HG-id> --entry E<n>`, `close <HG-id> --evidence ...` or `block <HG-id> --trigger ... --evidence ...`.",
              file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 epilog=f"Field meanings: {GUIDE} Part B.")
    top_where = ap.add_mutually_exclusive_group()
    top_where.add_argument("--task", dest="top_task", help=f"task dir; the file is <task>/{FILENAME}")
    top_where.add_argument("--file", dest="top_file", help="gap file path")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("add", help="append one row; prints its id")
    where = pa.add_mutually_exclusive_group()
    where.add_argument("--task", help=f"task dir; the file is <task>/{FILENAME}")
    where.add_argument("--file", help="gap file path")
    pa.add_argument("--seen-again", metavar="HG-NNN", help="record a repeat of this row")
    pa.add_argument("--corrects", metavar="HG-NNN", help="this row corrects that row")
    pa.add_argument("--stage")
    pa.add_argument("--area")
    pa.add_argument("--severity", choices=SEVERITIES)
    pa.add_argument("--instruction")
    pa.add_argument("--observed")
    pa.add_argument("--evidence")
    pa.add_argument("--cause")
    pa.add_argument("--workaround")
    pa.add_argument("--proposal")
    pa.add_argument("--status", default="open")
    pa.add_argument("--entry", metavar="E<n>", help="the plan entry that will fix this row (stored in Observed)")
    ph = sub.add_parser("hook", help="append one hook-error table row; prints its Seq")
    hw = ph.add_mutually_exclusive_group()
    hw.add_argument("--task", help=f"task dir; the file is <task>/{FILENAME}")
    hw.add_argument("--file", help="gap file path")
    for name in ("time", "hook", "target", "message", "decision", "effect", "logged-at"):
        ph.add_argument("--" + name)  # required unless --retract (checked below)
    ph.add_argument("--retract", metavar="SEQ|KEY",
                    help="append a marker row retracting a test-artefact hook error (a Seq of this table, or a log key)")
    ph.add_argument("--reason", help="why the row is a test artefact (with --retract)")
    ph.add_argument("--gap-row", default="none", help="HG-NNN, or `none` for a correct denial")
    pd = sub.add_parser("scan-denies", help="propose or write gap rows for repeated hook denials; never blocks")
    dw = pd.add_mutually_exclusive_group()
    dw.add_argument("--task", help=f"task dir; the file is <task>/{FILENAME}")
    dw.add_argument("--file", help="gap file path")
    pd.add_argument("--events", required=True, help="telemetry events.ndjson")
    pd.add_argument("--session", default="", help="only events of this session id")
    pd.add_argument("--min", type=int, default=DENY_TRIGGER)
    pd.add_argument("--write", action="store_true", help="append the rows (default: print proposals only)")
    for name, hp in (("close", "set the Status cell of a row of this file to closed (in place)"),
                     ("block", "set the Status cell of a row of this file to blocked: <trigger> (in place)"),
                     ("plan", "add the plan entry id to the Status cell of a row of this file (in place)"),
                     ("carry", "append a row that references a row of another task's gap file"),
                     ("status", "print the derived state of every row")):
        px = sub.add_parser(name, help=hp)
        xw = px.add_mutually_exclusive_group()
        xw.add_argument("--task", help=f"task dir; the file is <task>/{FILENAME}")
        xw.add_argument("--file", help="gap file path")
        if name != "status":
            px.add_argument("id", metavar="HG-NNN")
            px.add_argument("--stage")
        if name == "close":
            px.add_argument("--evidence", required=True)
            px.add_argument("--by", default="", metavar="HG-NNN|COMMIT")
        if name == "block":
            px.add_argument("--trigger", required=True, help="the revisit trigger")
            px.add_argument("--evidence", required=True)
            px.add_argument("--depends-on", required=True, dest="depends_on",
                            help="what the row waits for: another open HG-NNN, an existing path, a commit, or "
                                 "`external: <condition>` (a fixable row is closed or corrected, not blocked)")
        if name == "plan":
            px.add_argument("--entry", required=True, metavar="E<n>")
        if name == "carry":
            px.add_argument("--from", dest="src", required=True, help="the other task dir or gap file")
            px.add_argument("--entry", metavar="E<n>")
            px.add_argument("--evidence", default="")
        if name == "status":
            px.add_argument("--unplanned", action="store_true",
                            help="list OPEN rows with no entry id; exit 1 when any (pause readiness gate)")
            px.add_argument("--json", action="store_true")
    pf = sub.add_parser("fold", help="copy the derived state of an older file into its Status cells")
    fw = pf.add_mutually_exclusive_group()
    fw.add_argument("--task", help=f"task dir; the file is <task>/{FILENAME}")
    fw.add_argument("--file", help="gap file path")
    pf.add_argument("--dry-run", action="store_true", help="print the counts and write nothing")
    pc = sub.add_parser("check", help="verify a gap file")
    cw = pc.add_mutually_exclusive_group()
    cw.add_argument("--task", help=f"task dir; the file is <task>/{FILENAME}")
    cw.add_argument("--file", help="gap file path")
    pc.add_argument("pos_file", nargs="?", metavar="file", help="gap file path")
    pc.add_argument("--coverage", action="store_true", help="also fail on a --log key with no hook-error table row")
    pc.add_argument("--log", help="hook-error jsonl log (with --coverage)")
    pk = sub.add_parser("hook-scan", help="report or write hook-error rows for log keys that have none")
    kw = pk.add_mutually_exclusive_group()
    kw.add_argument("--task", help=f"task dir; the file is <task>/{FILENAME}")
    kw.add_argument("--file", help="gap file path")
    pk.add_argument("--log", required=True, help="hook-error jsonl log (_hook_errors.py)")
    pk.add_argument("--write", action="store_true", help="append the rows (default: report only, exit 1)")
    a = ap.parse_args(argv)

    if a.cmd in ("close", "block", "carry", "plan", "status", "fold"):
        try:
            path = _resolve(a)
            if a.cmd == "fold":
                counts = fold(path, a.dry_run)
                total = sum(counts.values())
                print(f"{total} rows folded" + (" (dry run, nothing written)" if a.dry_run and total else "")
                      + ": " + ", ".join(f"{k} {counts[k]}" for k in FOLD_BUCKETS))
            elif a.cmd == "close":
                print(f"{a.id} {close_row(path, a.id, a.evidence, a.by, a.stage or 'closure')}")
            elif a.cmd == "block":
                print(f"{a.id} {block_row(path, a.id, a.trigger, a.evidence, a.stage or 'blocked', a.depends_on)}")
            elif a.cmd == "plan":
                print(f"{a.id} {plan_row(path, a.id, a.entry)}")
            elif a.cmd == "carry":
                print(carry_row(path, a.id, Path(a.src), a.entry or "", a.evidence, a.stage or "carry"))
            else:
                return _status(path, a.unplanned, a.json)
        except GapError as e:
            print(f"gap_record.py {a.cmd}: {e}", file=sys.stderr)
            return 2
        return 0

    if a.cmd == "hook":
        if a.retract:
            if not (a.reason or "").strip():
                print("gap_record.py hook: --retract needs --reason", file=sys.stderr)
                return 2
            try:
                print(retract_hook(_resolve(a), a.retract, a.reason, a.logged_at or "")[0])
            except GapError as e:
                print(f"gap_record.py hook: {e}", file=sys.stderr)
                return 2
            return 0
        miss = [n for n in ("time", "hook", "target", "message", "decision", "effect", "logged_at")
                if not getattr(a, n)]
        if miss:
            print("gap_record.py hook: missing required field(s): "
                  + " ".join("--" + n.replace("_", "-") for n in miss), file=sys.stderr)
            return 2
        hv = {k: getattr(a, k) for k in ("time", "hook", "target", "message", "decision", "effect",
                                         "logged_at", "gap_row")}
        try:
            print(add_hook(_resolve(a), hv))
        except GapError as e:
            print(f"gap_record.py hook: {e}", file=sys.stderr)
            return 2
        return 0

    if a.cmd == "scan-denies":
        try:
            props, ids = scan_denies(Path(a.events), _resolve(a), a.session, a.min, a.write)
        except (GapError, OSError) as e:  # fail open: a gap scan never blocks the work
            print(f"gap_record.py scan-denies: skipped: {e}", file=sys.stderr)
            return 0
        for p in props:
            print("proposal " + p)
        for g in ids:
            print("wrote " + g)
        return 0

    if a.cmd == "hook-scan":
        try:
            gap = _resolve(a)
            keys, seqs = hook_scan(Path(a.log), gap, a.write)
        except (GapError, OSError) as e:
            print(f"gap_record.py hook-scan: {e}", file=sys.stderr)
            return 2
        for k in keys:
            print(("wrote Seq %d for " % seqs[keys.index(k)] if a.write else "uncovered ") + k)
        return 1 if keys and not a.write else 0

    if a.cmd == "check":
        try:
            target = _resolve(a)
        except GapError as e:
            print(f"gap_record.py check: {e}", file=sys.stderr)
            return 2
        if a.coverage != bool(a.log):
            print("gap_record.py check: --coverage and --log go together (check --coverage --log <hook-errors.jsonl>)",
                  file=sys.stderr)
            return 2
        problems, report = check(target, Path(a.log) if a.log else None)
        for ln in report:
            print(ln)
        for p in problems:
            print(f"PROBLEM {p}", file=sys.stderr)
        if problems:
            print(f"{len(problems)} problem(s). Fix: append a correcting row "
                  f"(`gap_record.py add --corrects HG-<NNN> ...`, fully valid; it clears the earlier row's problems); "
                  f"the Status cell changes only through `gap_record.py close|block|plan`; schema in {GUIDE} B3.", file=sys.stderr)
        return 1 if problems else 0

    values = {k: getattr(a, k) for k in ("seen_again", "corrects", "stage", "area", "severity",
                                         "instruction", "observed", "evidence", "cause",
                                         "workaround", "proposal", "status", "entry")}
    if a.seen_again:
        required = ("stage", "evidence")
    else:
        required = ("stage", "area", "severity", "instruction", "observed", "evidence",
                    "cause", "workaround", "proposal")
    missing = [k for k in required if not (values.get(k) or "").strip()]
    if missing:
        flags = " ".join(f"--{k.replace('_', '-')}" for k in missing)
        print(f"gap_record.py add: missing required field(s): {flags}. "
              f"Fix: pass each (write `none` where the guidance allows it; {GUIDE} B3).", file=sys.stderr)
        return 2
    if not STATUS_RE.match(values["status"]):
        print(f"gap_record.py add: --status {values['status']!r} is not {STATUS_FORMS}", file=sys.stderr)
        return 2
    try:
        gid = add(_resolve(a), values)
    except GapError as e:
        print(f"gap_record.py add: {e}", file=sys.stderr)
        return 2
    print(gid)
    if _is_claim_audit_area(values.get("area")):
        print(CLAIM_AUDIT_NOTE, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
