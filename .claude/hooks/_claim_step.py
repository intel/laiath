# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Decision function of `claim-step-gate` (claim-audit plan sections 4.1 and 4.2 rows 1 to 3, slice S4).

`step_decision(payload, rows, fold, now, ks=None, env=None, root=None)` is the decide function of `_claim_ledger.transact` for a PreToolUse
`Agent` or `Task` call: pure (no I/O, no clock), total over any payload and any ledger, and the one function `claim_funnel.py replay`
calls on a corpus entry of kind `step`. The hook file `claim-step-gate.py` is the thin shell (stdin, kill switch, `transact`, the deny
JSON). It returns `(result, specs)` exactly as `_claim_gate.gate_decision` does: `result` = `{decision: allow|deny, kind, text,
system}`, `specs` = the (kind, claim_id, owner, data, at) rows of ONE append.

THE DECISION (the reference model `Model.gate` rows 1 to 3 is the oracle, `test_claim_step_differential.py` runs both):
  * the call enters `step_decision` when it is an `Agent` or `Task` call whose `subagent_type` is a string of the schema list
    `downstream_known` (exact, no strip); every other call is untouched and reads no ledger; however, only `hold_types`
    (`implement`, `kernel-design-impl`, `kernel-implement`) hold on blockers and only `null_check_types` run the null check;
    other `downstream_known` values are informational labels;
  * a BLOCKER for the type is a claim whose `downstream_agent` is that type and that is not closed and in the blocking class as the
    fold derives it (`Fold.blocking`: never the declared criticality); only `hold_types` (`implement`, `kernel-design-impl`, `kernel-implement`) hold on blockers and only `null_check_types` run the null check; other `downstream_known` values are informational labels (a claim holds only its own `hold_types` type);
  * the call is denied while a blocker has no released HOLD: the first deny for (claim, type) opens the dispatch-step HOLD (T3 starts
    at `now`), a repeat deny writes only `step_denied`, a HOLD that T3 or C3 ended releases a reversible claim and drops an
    irreversible one (STEP-DROPPED, a standing deny that ends when the claim closes); a released HOLD never opens again;
  * the prompt is never read for the BLOCKER decision: a header that lists the blocker's id does not allow (plan 4.2 row 2, DR-S4-3). The
    NULL-CLAIM check (no blocker for the type) does read it: see `step_decision`;
  * outside `deny_delivery_proved` (and `CLAIM_GATE_PROVE`) nothing is enforced: allow, one `hook_gap(combo_unproved)` and no HOLD
    (DR-S4-1);
  * there is no counter: the HOLD's lifetime bounds the deny (R41), a deny never restarts T1 and never blocks a Stop.
Order of the checks: not in scope; unusable session; kill switch; detected hash-chain break; then the lazy rows that are due
(`write_due_rows`, `lazy_step_specs`) join every outcome, the decision proper follows. Stdlib only.
"""
import json
import os
import re
import stat
import time
import _claim_cite as C
import _task_pointer as _TP
import _claim_fold as F
import _claim_gate as G
import _claim_ledger as L
import _claim_pass_gate as PG
import _claim_register as Rg
import _claim_schema as S

SLICE = "S4"
CLAIM_ID_RE = C.CLAIM_ID_RE                       # the claim id form and the brief reader are `_claim_cite`'s, shared with the pass gate (R1-rework-6)
_CLAIM_ID_LINE_RE = re.compile(r'^\s*(?:-\s+)?claim_id\s*:\s*(["\']?)(c\d+)\1\s*(?:#.*)?$')
NO_CLAIM_PHRASE_RE = C.NO_CLAIM_PHRASE_RE
TOOL = "Agent"                      # `Task` is the same tool under its older name (`_claim_gate.classify`)
BLOCKERS_ROW_MAX = 100              # ids of one `step_denied` row (a bound on the row; the text is cut at `ladder_notice_claims_max`)
ID_MAX_CHARS = 80
CAUSE_MAX_CHARS = 40
NOT_LISTED = "PASS, but not listed in this task's claim files (claims/*.yaml)"      # reason when a cited PASS id is absent from the task's claim files


def _utc(ts):
    """Format epoch seconds `ts` as UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`), matching `claim_funnel.py`."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def real_cwd(cwd):
    """R2-ca2r2-1: the payload `cwd` with every symlink resolved (a value that is no non-empty string is returned unchanged, for `L.project_root` to treat as no start), so the walk to the project root follows the
    real directory: a cwd that is a symlink to a project subdirectory finds the same `.laiath` ancestor as the subdirectory itself. Total."""
    if not isinstance(cwd, str) or not cwd:
        return cwd
    try:
        return os.path.realpath(cwd)
    except (ValueError, OSError):
        return cwd


def cwd_project_root(cwd):
    """R2-ca2r2-5: the project root found from the payload `cwd` ALONE (the nearest ancestor of its real path that holds `.laiath/`, else the
    real path itself; no cwd: the process directory). It never reads CLAUDE_PROJECT_DIR, so the decision of a caller that passes no root does not
    depend on the environment; the hook entry resolves its own root (the environment first, as the ledger does) and passes it to `step_decision`.
    Total."""
    try:
        real = real_cwd(cwd)
        start = os.path.abspath(real if isinstance(real, str) and real else os.getcwd())
    except OSError:
        start = os.sep
    d = start
    while True:
        if os.path.isdir(os.path.join(d, ".laiath")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return start
        d = parent


def _extract_brief_claims(payload, root):
    """The briefs the prompt names and their `## Claims` sections: `_claim_cite.brief_claims`, the one reader both dispatch gates use
    (R1-rework-6). Total."""
    return C.brief_claims(payload, root)


_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "n": "\n", "t": "\t", "r": "\r", "0": "\0", "b": "\b", "f": "\f", " ": " ",
            "e": "\x1b", "a": "\a", "v": "\v", "N": "\x85", "_": "\xa0", "L": "\u2028", "P": "\u2029"}
_HEX_ESCAPES = {"x": 2, "u": 4, "U": 8}
_CLAIM_LINE_RE = re.compile(r'^(\s*)((?:-\s+)?)claim\s*:(.*)$')            # linear: the value is stripped in Python (a lazy `.*?\s*$` backtracks quadratically)
_BLOCK_HEAD_RE = re.compile(r'[>|][+\-0-9]*\s*(?:#.*)?$')
_CLAIM_KEY_QUOTED_RE = re.compile(r'''^\s*(?:-\s+)?["']claim["']\s*:''')                # R2-w7review2a-1: a quoted key (`"claim":`), not the simple form
_CLAIM_KEY_FLOW_RE = re.compile(r'''[{\[,?]\s*["']?claim["']?\s*:''')                    # a flow item (`- {claim: x}`, `[{claim: x}]`) or a complex key (`? claim`)


def _names_claim_key(ln):
    """R2-w7review2a-1: does a line the simple `claim:` form did not match still name `claim` as a mapping key (quoted key, flow mapping item or flow sequence value)?
    The reader reads none of these shapes, so the caller counts the line unreadable (fail closed). A comment line names nothing. Total."""
    if ln.lstrip().startswith("#"):
        return False
    return bool(_CLAIM_KEY_QUOTED_RE.match(ln) or _CLAIM_KEY_FLOW_RE.search(ln))


def _double_quoted(s):
    """R1-w7fixa-1: the text of the double-quoted YAML scalar that starts at `s[0]` (a `\"`), with `\\\"`, `\\\\`, `\\n` and the other YAML escapes decoded; None when it
    never closes or holds an escape this reader does not know. Total."""
    out, i = [], 1
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            e = s[i + 1:i + 2]
            if e == "\n":                                   # R2-w7review2a-1: an escaped line break is no character and drops the break (the lines arrive joined by a line break)
                i += 2
                continue
            if e in _ESCAPES:
                out.append(_ESCAPES[e])
                i += 2
                continue
            n = _HEX_ESCAPES.get(e)
            digits = s[i + 2:i + 2 + n] if n else ""
            if n and len(digits) == n and all(c in "0123456789abcdefABCDEF" for c in digits):
                try:
                    out.append(chr(int(digits, 16)))
                except (ValueError, OverflowError):
                    return None
                i += 2 + n
                continue
            return None
        if ch == '"':
            return "".join(out)
        out.append(" " if ch == "\n" else ch)           # an unescaped line break folds to one space
        i += 1
    return None


def _single_quoted(s):
    """R1-w7fixa-1: the text of the single-quoted YAML scalar that starts at `s[0]` (a `'`; `''` is one quote); None when it never closes. Total."""
    out, i = [], 1
    while i < len(s):
        if s[i] == "'":
            if s[i + 1:i + 2] == "'":
                out.append("'")
                i += 2
                continue
            return "".join(out)
        out.append(s[i])
        i += 1
    return None


def _parse_claim_lines(lines, bad_lines=None):
    """Extract `(texts, unreadable)` of the `claim:` entries of a claim YAML file given as a list of lines. A scalar is read whole: a plain or quoted scalar that
    continues on lines indented deeper than its key, a block scalar (`>`, `>-`, `|`, `|-`), and `\\\"` and the other double-quote escapes. `unreadable` counts the
    entries whose text cannot be read to a non-empty string (an alias, a tag, a flow value, an unclosed quote, an unknown escape, an empty value): the caller then
    switches the task filter off (fail closed). Lines a scalar consumed are never read as entries. R2-w7review2a-1: a plain scalar ends at a ` #` comment and
    continues over a blank line while the next non-blank line is indented deeper than its key; an escaped line break of a double-quoted scalar is dropped before
    the lines are joined; a line that names `claim` as a key in a shape this reader does not read (quoted key, flow item, flow sequence value) and a plain
    scalar with text after its comment count as unreadable: where a shape is not read exactly, the entry is unreadable. `bad_lines`, when a list, receives the
    1-based line of every unreadable entry (the line that names its `claim` key), for a caller that reports where the file is wrong. Total."""
    texts, unreadable, i = [], 0, 0
    while i < len(lines):
        m = _CLAIM_LINE_RE.match(lines[i])
        i += 1
        start = i                                        # the 1-based line of this entry
        if not m:
            if _names_claim_key(lines[i - 1]):
                unreadable += 1
                if bad_lines is not None:
                    bad_lines.append(start)
            continue
        keycol = len(m.group(1)) + len(m.group(2))
        v = m.group(3).strip()
        block = bool(_BLOCK_HEAD_RE.match(v))
        quoted = v[:1] in ("\"", "'")
        plain = not block and not quoted
        closed = False                                   # a plain scalar a comment ended: a deeper line after it is no part of the value (and no valid YAML)
        if plain and v[:1] == "#":                       # `claim: # note`: no value on this line, the value (if any) is on the lines below
            v = ""
        elif plain and v:
            first = re.split(r'\s#', v, maxsplit=1)[0].rstrip()
            closed = first != v
            v = first
        bad = False
        cont = []
        while i < len(lines):
            ln = lines[i]
            if not ln.strip():
                if quoted:
                    cont.append("")                      # a blank line inside quotes is a line break of the value
                i += 1                                   # R2-w7review2a-1: a blank line inside a plain scalar is skipped, the scalar goes on while the next line is deeper than the key
                continue
            if len(ln) - len(ln.lstrip()) <= keycol:
                break
            if plain and ln.lstrip().startswith("#"):
                break
            if plain:
                if closed:
                    bad = True                           # text after a comment: not read
                    break
                part = ln.strip()
                body = re.split(r'\s#', part, maxsplit=1)[0].rstrip()      # R2-w7review2a-1: a continuation line loses its trailing comment and ends the scalar
                closed = body != part
                cont.append(body)
            else:
                cont.append(ln.lstrip() if v[:1] == '"' else ln.strip())
            i += 1
        if bad:
            t = None
        elif block:
            t = " ".join(cont)
        elif v[:1] == '"':
            t = _double_quoted("\n".join([m.group(3).lstrip()] + cont))       # R2-w7review2a-1: lines joined by a line break, so an escaped one can be dropped
        elif v[:1] == "'":
            t = _single_quoted(" ".join([v] + cont))
        elif v[:1] in ("&", "*", "!", "[", "{"):
            t = None
        else:
            t = " ".join([v] + cont) if v else " ".join(cont)
        t = " ".join(t.split()) if isinstance(t, str) else None
        if t:
            texts.append(t)
        else:
            unreadable += 1
            if bad_lines is not None:
                bad_lines.append(start)
    return texts, unreadable


def _norm_task_dir_exists(root, rel):
    """True when `rel` (or `.laiath/<rel>`) names an existing directory under `root`. Total."""
    if not isinstance(root, str) or not root or not isinstance(rel, str) or not rel:
        return False
    for base in (rel, os.path.join(".laiath", rel)):
        if os.path.isdir(os.path.join(root, base)):
            return True
    return False


def _resolve_claim_task(root, rel):
    """Canonical `realpath` of a repo-relative task directory strictly inside `<root>/.laiath/tasks/`, else None. Total."""
    if not isinstance(root, str) or not root or not isinstance(rel, str):
        return None
    r = rel.strip().replace("\\", "/").strip("/")
    if not r or rel.strip().startswith("/") or ".." in r.split("/"):
        return None
    if r.startswith(".laiath/tasks/"):
        cand = os.path.join(root, r)
    elif r.startswith("tasks/"):
        cand = os.path.join(root, ".laiath", r)
    elif "/" not in r:
        cand = os.path.join(root, ".laiath", "tasks", r)
    else:
        return None
    try:
        real_tasks = os.path.realpath(os.path.join(root, ".laiath", "tasks"))
        real_archive = os.path.join(real_tasks, "archive")
        rc = os.path.realpath(cand)
    except (OSError, ValueError):
        return None
    if rc == real_tasks or rc == real_archive or not rc.startswith(real_tasks + os.sep):
        return None
    return rc


def _read_claim_paths(root, rel, which, seen, stamped_ids=None):
    """Read claim files of `rel` returned by `_claim_register.task_claim_files(root, rel, which)`. Total."""
    if not isinstance(root, str) or not root:
        return []
    out = []
    for raw_p in Rg.task_claim_files(root, rel, which):
        path = raw_p if os.path.isabs(raw_p) else os.path.join(root, raw_p)
        if not os.path.isfile(path):
            continue
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        label = rel.rstrip("/") + "/claims/" + os.path.basename(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except (OSError, UnicodeError):                # an unreadable claim file is no claim (fail closed), never an allow
            out.append((label, [], 1))
            continue
        if stamped_ids is not None:
            for ln in lines:
                m = _CLAIM_ID_LINE_RE.match(ln)
                if m:
                    stamped_ids.add(m.group(2))
        texts, unreadable = _parse_claim_lines(lines)
        out.append((label, texts, unreadable))
    return out


def _task_claim_sets(payload, root, read_prompt=True):
    """Resolve the ownership (`claims/*.yaml`) and null (`claims/plan-*.yaml`) claim-file sets for this dispatch.
    Three task-resolution rules, triggered on "no `claims/plan-*.yaml`" (never on "no `claims/` dir"):
      1. every `tasks/<name>` dir the prompt names (when `read_prompt` is true);
      2. if no named dir has `claims/plan-*.yaml`: the session pointer (`_task_pointer`);
      3. if that task has no `claims/plan-*.yaml`: `_parent_task` (stage child).
    The ownership set is the union over every dir visited. Total."""
    named = []
    session_filtered = False
    if read_prompt:
        ti = payload.get("tool_input") if isinstance(payload, dict) else {}
        prompt = ti.get("prompt", "") if isinstance(ti, dict) else ""
        for m in re.finditer(r'((?:\.laiath/)?tasks/[^/\s]+)/', prompt if isinstance(prompt, str) else ""):
            if m.group(1) not in named:
                named.append(m.group(1))
        if isinstance(root, str) and root:
            try:
                session_task = _pointer_text(root)
            except (OSError, UnicodeError):
                session_task = ""
            if session_task:                           # a session pointer decides: keep only the `WP-BRIEF:` line's task, ignore other cited task paths
                brief_tasks = []
                for bm in re.finditer(r'WP-BRIEF:\s*((?:\.laiath/)?tasks/[^/\s]+)/', prompt if isinstance(prompt, str) else ""):
                    brief_tasks.append(bm.group(1))
                named = [n for n in named if n in brief_tasks]
                session_filtered = True
    own_info, null_info = [], []
    seen_own, seen_null = set(), set()
    null_by_task = {}
    named_existing = []
    named_with_own = []
    visited_dirs = set()
    own_ids = set()

    def _mark_visited(rel):
        rp = _resolve_claim_task(root, rel)
        if rp is not None:
            visited_dirs.add(rp)

    for rel in named:
        if _norm_task_dir_exists(root, rel):
            named_existing.append(rel)
            _mark_visited(rel)
        o = _read_claim_paths(root, rel, "own", seen_own, stamped_ids=own_ids)
        n = _read_claim_paths(root, rel, "null", seen_null)
        if o:
            own_info.extend(o)
            named_with_own.append(rel)
            _mark_visited(rel)
        if n:
            null_info.extend(n)
            null_by_task.setdefault(rel, []).extend(n)

    cur = ""
    cur_unreadable = False
    used_current = False
    used_parent = None
    if session_filtered or not null_info:              # trigger on no `claims/plan-*.yaml`, never on no `claims/` dir (A3-3)
        if isinstance(root, str) and root:
            try:
                cur = _pointer_text(root)
            except (FileNotFoundError, NotADirectoryError):
                pass
            except (OSError, UnicodeError):          # a pointer that exists but cannot be read names a task nobody can see: deny
                cur_unreadable = True
        if cur_unreadable:
            fail = ("<session pointer>", [], 1)
            own_info.append(fail)
            null_info.append(fail)
            null_by_task.setdefault("<session pointer>", []).append(fail)
        elif cur:
            used_current = True
            _mark_visited(cur)
            o = _read_claim_paths(root, cur, "own", seen_own, stamped_ids=own_ids)
            n = _read_claim_paths(root, cur, "null", seen_null)
            own_info.extend(o)
            if n:
                null_info.extend(n)
                null_by_task.setdefault(cur, []).extend(n)
            else:
                par = _parent_task(root, cur)
                if par:
                    po = _read_claim_paths(root, par, "own", seen_own, stamped_ids=own_ids)
                    pn = _read_claim_paths(root, par, "null", seen_null)
                    own_info.extend(po)
                    if pn:
                        null_info.extend(pn)
                        null_by_task.setdefault(par, []).extend(pn)
                    if po or pn or _norm_task_dir_exists(root, par):
                        used_parent = (par, cur)
                        _mark_visited(par)
        if not cur and not cur_unreadable and not null_info:
            for rel in named_existing:
                par = _parent_task(root, rel)
                if par:
                    po = _read_claim_paths(root, par, "own", seen_own, stamped_ids=own_ids)
                    pn = _read_claim_paths(root, par, "null", seen_null)
                    own_info.extend(po)
                    if pn:
                        null_info.extend(pn)
                        null_by_task.setdefault(par, []).extend(pn)
                    if po or pn or _norm_task_dir_exists(root, par):
                        _mark_visited(par)
                    if (po or pn) and used_parent is None:
                        used_parent = (par, rel)

    missing_plan = [rel for rel in named_existing
                    if rel not in null_by_task and (_parent_task(root, rel) not in null_by_task)]
    if not missing_plan and not null_info and used_current:
        missing_plan = [cur]

    if not own_info:
        filter_src = "filter: none (no claim file): every claim of this session"
    elif used_parent is not None:
        filter_src = f"filter: {used_parent[0]} (parent of {used_parent[1]})"
    elif named_with_own:
        filter_src = f"filter: claims/*.yaml of {', '.join(named_with_own)}"
    elif used_current:
        filter_src = f"filter: {cur} (session task pointer)"
    else:
        filter_src = "filter: none (no claim file): every claim of this session"

    return {
        "own": own_info,
        "null": null_info,
        "null_by_task": null_by_task,
        "missing_plan": missing_plan,
        "filter_src": filter_src,
        "visited_dirs": visited_dirs,
        "own_ids": own_ids,
    }


def _task_claim_info(payload, root, which="own"):
    """Return the claim YAML files (`claims/*.yaml` for `which="own"`, `claims/plan-*.yaml` for `which="null"`) of the task(s)
    this dispatch belongs to, as a list of `(file label, texts, unreadable)`, one per file that exists (empty when there is none). Total."""
    sets = _task_claim_sets(payload, root, read_prompt=True)
    return sets["null"] if which == "null" else sets["own"]


def _parent_task(root, cur):
    """The `parent` of task `cur` (a repo-relative task dir) from its `task.json`, as a `tasks/<name>` path, or None. Total."""
    for base in (cur, os.path.join(".laiath", cur)):
        try:
            with open(os.path.join(root, base, "task.json"), "r", encoding="utf-8") as f:
                par = json.load(f).get("parent")
        except (OSError, UnicodeError, ValueError, AttributeError):
            continue
        if isinstance(par, str) and par.strip() and not os.path.isabs(par) and ".." not in par.split("/"):
            par = par.strip().rstrip("/")
            return par if par.startswith(("tasks/", ".laiath/tasks/")) else "tasks/" + par
    return None


def _task_claim_texts(payload, root, which="own"):
    """`_task_claim_info` without the `unreadable` count: a list of `(file label, texts)`. Total."""
    return [(label, texts) for label, texts, _unreadable in _task_claim_info(payload, root, which=which)]


def _own_claim_texts(root):
    """Compute the filter of `step_blockers` for the task this session's pointer (`_task_pointer`) names: the set of `S.norm_text` claim texts of its claim YAML files
    (`claims/*.yaml`), or None (no filter, every blocker holds) when there is none with a claim or when any claim entry or file cannot be read (fail closed). Total."""
    info = _task_claim_sets({"tool_input": {}}, root, read_prompt=False)["own"]
    if any(unreadable for _label, _texts, unreadable in info):
        return None
    return {S.norm_text(t) for _label, texts, _u in info for t in texts} or None


_TASKS_SCAN_CAP = 400               # the most task dirs `_task_marks` reads (a bound on the I/O of one blocked decision)


def _find_dot_laiath_root(start):
    """Nearest ancestor directory holding `.laiath/`, else None. Total."""
    d = start
    while isinstance(d, str) and d:
        if os.path.isdir(os.path.join(d, ".laiath")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent
    return None


def _task_marks(task_dir, root=None):
    """The marks that tie a claim to the task in `task_dir` (an absolute dir): the `S.norm_text` claim texts of its `claims/*.yaml`
    files (via `_claim_register.task_claim_files` plus guarded legacy top-level claim YAML files if present) and the agent ids of its
    `subtasks.json` (`agent_calls`, written on each agent's return), and `bad`: True when the dir or one of its claim YAML files cannot be
    read, resolves outside `task_dir` / is not a regular file, or holds an unreadable claim entry. Total."""
    texts, agents, bad = set(), set(), False
    try:
        real_task = os.path.realpath(task_dir)
        names = sorted(os.listdir(real_task))
    except (OSError, ValueError):
        return texts, agents, True
    eff_root = root if (isinstance(root, str) and root) else _find_dot_laiath_root(os.path.dirname(real_task))
    claim_paths = []
    for n in names:
        if not n.startswith(".") and n.startswith("claims") and n.endswith(".yaml"):
            cand = os.path.join(real_task, n)
            try:
                rf = os.path.realpath(cand)
                if rf.startswith(real_task + os.sep) and stat.S_ISREG(os.stat(rf).st_mode):
                    claim_paths.append(rf)
                else:
                    bad = True
            except (OSError, ValueError):
                bad = True
    claims_dir = os.path.join(real_task, "claims")
    if os.path.lexists(claims_dir):
        try:
            rc = os.path.realpath(claims_dir)
            in_task = rc == os.path.join(real_task, "claims") or rc.startswith(real_task + os.sep)
            if not (in_task and os.path.isdir(rc)):
                bad = True
            else:
                sub_names = sorted(os.listdir(rc))
                yaml_names = [sn for sn in sub_names if not sn.startswith(".") and sn.endswith(".yaml")]
                discovered = None
                if isinstance(eff_root, str) and eff_root:
                    try:
                        real_root = os.path.realpath(eff_root)
                        if real_task.startswith(real_root + os.sep):
                            task_rel = os.path.relpath(real_task, real_root).replace(os.sep, "/")
                            discovered = Rg.task_claim_files(eff_root, task_rel, "own")
                    except (OSError, ValueError):
                        discovered = None
                if discovered is not None:
                    kept = {os.path.basename(p) for p in discovered}
                    if any(sn not in kept for sn in yaml_names):
                        bad = True
                    claim_paths.extend(discovered)
                else:
                    for sn in yaml_names:
                        cand = os.path.join(rc, sn)
                        try:
                            rf = os.path.realpath(cand)
                            if rf.startswith(rc + os.sep) and stat.S_ISREG(os.stat(rf).st_mode):
                                claim_paths.append(rf)
                            else:
                                bad = True
                        except (OSError, ValueError):
                            bad = True
        except (OSError, ValueError):
            bad = True
    for path in claim_paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                found, unreadable = _parse_claim_lines(f.read().splitlines())
        except (OSError, UnicodeError, ValueError):
            bad = True
            continue
        bad = bad or bool(unreadable)
        texts.update(S.norm_text(t) for t in found)
    sub_path = os.path.join(real_task, "subtasks.json")
    if os.path.lexists(sub_path):
        try:
            rs = os.path.realpath(sub_path)
            if rs.startswith(real_task + os.sep) and stat.S_ISREG(os.stat(rs).st_mode):
                with open(rs, "r", encoding="utf-8") as f:
                    items = json.load(f).get("items")
                for item in (items.values() if isinstance(items, dict) else ()):
                    calls = item.get("agent_calls") if isinstance(item, dict) else None
                    if isinstance(calls, dict):
                        agents.update(k for k in calls if isinstance(k, str) and k)
        except (OSError, UnicodeError, ValueError, AttributeError):
            pass
    return texts, agents, bad


def _pointer_text(root):
    """The current-task pointer text of this session (`_task_pointer.read_pointer_strict`); FileNotFoundError when none."""
    return _TP.read_pointer_strict(root)


def _foreign_scope(root):
    """For a current task whose claim files give no filter (no claim file yet, as in a task just created), return `(foreign, filter_src)`
    or `(None, None)`: `foreign(claim, claims)` is True for a task-bound claim belonging to ANOTHER task.
    When `Claim.task` is a non-empty task path, ownership is resolved directly against `{cur, parent}` with zero sibling-dir I/O unless
    a blocker has `Claim.task is None` (legacy rows), in which case `.laiath/tasks/*` and `.laiath/tasks/archive/*` are lazily scanned once
    (up to `_TASKS_SCAN_CAP`, skipping D-11 empty-evidence no-claim boilerplate text comparison). Returns `(None, None)` when the session task pointer
    is absent/unreadable/invalid or an own claim YAML file cannot be read in full (fail closed). Total."""
    try:
        cur = _pointer_text(root).replace("\\", "/").rstrip("/")
    except (OSError, UnicodeError, ValueError):
        return None, None
    if not cur:
        return None, None
    cur_real = _resolve_claim_task(root, cur)
    if cur_real is None:
        return None, None
    par = _parent_task(root, cur)
    par_real = _resolve_claim_task(root, par) if par else None
    mine = {p for p in (cur_real, par_real) if p}
    if not mine:
        return None, None
    own_t, own_a = set(), set()
    for d in sorted(mine):                         # the current task and its parent are always read, outside the scan cap
        if not os.path.isdir(d):
            continue
        t, a, bad = _task_marks(d, root=root)
        if bad:                                    # an own claim file that cannot be read in full: no filter, every blocker holds (fail closed)
            return None, None
        own_t |= t
        own_a |= a
    if par and par_real and os.path.isdir(par_real):
        filter_src = f"filter: {par} (parent of {cur}, no claim file; foreign-task claims excluded)"
    else:
        filter_src = f"filter: {cur} (session task pointer, no claim file; foreign-task claims excluded)"

    cache = [None]

    def _other_marks():
        if cache[0] is not None:
            return cache[0]
        tasks = os.path.join(root, ".laiath", "tasks")
        dirs = []
        for base in (tasks, os.path.join(tasks, "archive")):
            try:
                names = sorted(os.listdir(base), reverse=True)   # newest first (task dirs carry a date prefix): the cap drops the oldest
            except (OSError, ValueError):
                continue
            for n in names:
                if n == "archive":
                    continue
                d = os.path.join(base, n)
                if not os.path.isdir(d) or os.path.realpath(d) in mine:
                    continue
                if base != tasks and len(n) == 7 and n[4] == "-" and n[:4].isdigit() and n[5:].isdigit():
                    try:
                        subnames = sorted(os.listdir(d), reverse=True)
                    except (OSError, ValueError):
                        continue
                    for sn in subnames:
                        sd = os.path.join(d, sn)
                        if os.path.isdir(sd) and os.path.realpath(sd) not in mine:
                            dirs.append(sd)
                else:
                    dirs.append(d)
        oth_t, oth_a = set(), set()
        for d in dirs[:_TASKS_SCAN_CAP]:               # a task past the cap ties nothing: its claims still hold (fail closed)
            t, a, _bad = _task_marks(d, root=root)
            oth_t |= t
            oth_a |= a
        cache[0] = (oth_t, oth_a)
        return cache[0]

    def foreign(c, claims):
        ctask = getattr(c, "task", None)
        if ctask == "":
            return False
        texts = _claim_texts_of(c, claims)
        if any(t in own_t for t in texts):
            return False
        if isinstance(ctask, str):
            resolved = _resolve_claim_task(root, ctask)
            return False if resolved is None else (resolved not in mine)
        if ctask is not None:
            return False
        agent = c.owner.rpartition(":")[2] if isinstance(getattr(c, "owner", None), str) else ""
        if agent and agent in own_a:
            return False
        oth_t, oth_a = _other_marks()
        exempt = S._is_no_claim_exempt({"claim": getattr(c, "text", "") or "", "evidence": getattr(c, "evidence", ())})
        return (not exempt and any(t in oth_t for t in texts)) or bool(agent and agent in oth_a)

    return foreign, filter_src


def _foreign_filter(root):
    """For a current task whose claim files give no filter, return the `foreign(claim, claims)` predicate else None. Total."""
    return _foreign_scope(root)[0]


_FIX_WALK_CAP = 8


def _fixed_by_live_pass(c, claims):
    """P2 (issue 6): a claim closed CORRECTED by a fix whose chain ends at a PASS claim that is not superseded. The walk follows `successor`
    and, from a superseded PASS, the claim that corrects it (`pass_superseded_by`); a cycle ends it and so do `_FIX_WALK_CAP` steps. Total."""
    seen, cur = set(), c
    for _ in range(_FIX_WALK_CAP):
        if id(cur) in seen:
            return False
        seen.add(id(cur))
        if cur is not c and cur.state == "PASS" and cur.pass_superseded_by is None:
            return True
        nid = cur.successor or (cur.pass_superseded_by if cur.state == "PASS" else None)
        cur = claims.get(nid) if isinstance(nid, str) else None
        if cur is None:
            return False
    return False


def _has_refute_ref(c):
    """True when REFUTED claim `c` carries a `refute_ref` fold field (decision or disposition row index/ref). Total."""
    ref = getattr(c, "refute_ref", None)
    if ref is None:
        return False
    return bool(ref.strip()) if isinstance(ref, str) else True


def _drifted_paths(c, root):
    """Sorted list of evidence paths whose hash differs from `c.evidence_hash` under `root`, else []. Total."""
    if not getattr(c, "evidence_hash", None) or not isinstance(root, str) or not root:
        return []
    cur = S.evidence_hashes(c.evidence, root)
    if cur == c.evidence_hash:
        return []
    keys = sorted(set(c.evidence_hash) | set(cur))
    return [k for k in keys if cur.get(k) != c.evidence_hash.get(k)]


def _not_foreign_stamped_task(c, own_tasks):
    """True unless `c` carries a valid non-empty `Claim.task` resolving outside `visited_dirs` whose `claim_id` is absent from `own_ids`. Total."""
    if own_tasks is None:
        return True
    root, visited_dirs, own_ids = own_tasks
    if not visited_dirs:
        return True
    ctask = getattr(c, "task", None)
    if ctask is None or ctask == "":
        return True
    if not isinstance(ctask, str):
        return False
    resolved = _resolve_claim_task(root, ctask)
    if resolved is None:
        return False
    return resolved in visited_dirs or getattr(c, "claim_id", None) in own_ids


def _blocker_in_scope(c, claims, own, own_tasks=None):
    """True when blocker `c` belongs to the current task's scope (`own` filter or `Claim.task` provenance). Total."""
    ctask = getattr(c, "task", None)
    if ctask == "":
        return True
    if own is None:
        return True
    if own_tasks is not None:
        root, visited_dirs, own_ids = own_tasks
        if visited_dirs:
            if isinstance(ctask, str):
                resolved = _resolve_claim_task(root, ctask)
                if resolved is None or resolved in visited_dirs:
                    return True
                return getattr(c, "claim_id", None) in own_ids
            if ctask is not None:
                return True
    return any(t in own for t in _claim_texts_of(c, claims))


def _by_text_map(fold, own_tasks=None):
    """Map normalized text -> list of claims in `fold` (current, earlier revisions, and predecessor chain), excluding foreign `Claim.task`s. Total."""
    by_text = {}
    for c in fold.claims.values():
        if not _not_foreign_stamped_task(c, own_tasks):
            continue
        for text in _claim_texts_of(c, fold.claims):
            group = by_text.setdefault(text, [])
            if c not in group:
                group.append(c)
    return by_text


def _is_withdrawn_text(by_text, t):
    """True when every ledger claim matching `t` is closed CORRECTED with cause `withdrawn`. Total."""
    cs = by_text.get(S.norm_text(t), [])
    return bool(cs) and all(c.state == "CORRECTED" and c.cause == "withdrawn" for c in cs)


def _yaml_claim_gaps(fold, texts, root=None, own_tasks=None):
    """F-10 for the claim texts of `claims/plan-*.yaml`: `(to_dispatch, to_decide, to_wait)`, what still blocks the dispatch. A text is satisfied by
    a standing PASS claim (not superseded, and not drifted before pin; a `design_premise` PASS stands through that drift), a DEFERRED claim, a REFUTED claim with its `refute_ref` fold field,
    a CORRECTED claim with cause `corrected`, or a CORRECTED claim with a live-PASS successor; a CORRECTED(withdrawn) text is dropped when no
    non-withdrawn claim holds that text (the across-files all-withdrawn rule runs per task in `step_decision`). A text whose claim can take a
    main decision (`decision_open`: FAIL, UNRESOLVED, AWAITING_MAIN, ORPHANED) goes to `to_decide`; a waiting or unpinned-drifted PASS claim goes
    to `to_wait`; every other text goes to `to_dispatch`. Total."""
    by_text = _by_text_map(fold, own_tasks=own_tasks)
    to_dispatch, to_decide, to_wait = [], [], []
    for t in texts:
        cs = by_text.get(S.norm_text(t), [])
        if cs and all(c.state == "CORRECTED" and c.cause == "withdrawn" for c in cs):
            continue
        active_cs = [c for c in cs if not (c.state == "CORRECTED" and c.cause == "withdrawn")]
        unpinned_drifted = []
        pass_ok = False
        for c in active_cs:
            if c.state == "PASS" and c.pass_superseded_by is None:
                drifted = [] if getattr(c, "pinned", False) else _drifted_paths(c, root)
                # a PASS with no downstream type is never cited or pinned (`_claim_pass_gate._claim_reason` "PASS is for no downstream agent", `_allow_cited`/`_pin_specs` skip it), so its drift is permanent and gates nothing
                if drifted and c.claim_kind != "design_premise" and c.downstream is not None:      # a design premise is realised by editing its evidence, so its drift is delivery, not staleness
                    unpinned_drifted.append((c, drifted))
                else:
                    pass_ok = True
                    break
        if pass_ok:
            continue
        if any(c.state == "DEFERRED" for c in active_cs):
            continue
        if any(c.state == "REFUTED" and _has_refute_ref(c) for c in active_cs):
            continue
        if any(c.state == "CORRECTED" and (c.cause == "corrected" or _fixed_by_live_pass(c, fold.claims)) for c in active_cs):
            continue
        open_ = [c.claim_id for c in active_cs if F.Fold.decision_open(c)]
        waiting = [f"{c.claim_id} ({c.state})" for c in active_cs if c.state in ("PENDING", "CORRECTED", "AWAITING_MAIN", "REFUTED")]
        drifted_msg = [f"{c.claim_id} (PASS, evidence drifted: {', '.join(d)})" for c, d in unpinned_drifted]
        if open_:
            to_decide.append(open_[0])
        elif drifted_msg:
            to_wait.append(drifted_msg[0])
        elif waiting:
            to_wait.append(waiting[0])
        else:
            to_dispatch.append(t)
    return to_dispatch, to_decide, to_wait


_DRIFT_WAIT_RE = re.compile(r"^(c\d+) \(PASS, evidence drifted: (.*)\)$")      # the `to_wait` text `_yaml_claim_gaps` writes for an unpinned-drifted PASS


def _drift_text(cid, paths, typ):
    """`(cause, fix)` of the deny for a PASS claim that lost standing because evidence changed after the PASS: the claim id, the changed
    file and the one action. A drifted `wp/` or `fix/` brief gets the self-evidence wording: citing a claim edits the brief that is its evidence."""
    shown = ", ".join(paths[:2]) + (f" (+{len(paths) - 2} more)" if len(paths) > 2 else "")
    brief = next((p for p in paths if S._BRIEF_EVIDENCE.search(p.replace("\\", "/"))), None)
    cause = f"claim {cid} was PASS but its evidence {shown} changed after the PASS, so it gives no standing for {typ}."
    if brief:
        cause += f" {brief} is a WP brief: citing a claim under its ## Claims edits it, so a claim that uses its own brief as evidence can never stand."
    fix = ("register a fresh claim (new label, same covers_wp) whose evidence is a file that stays unchanged and is not the brief you cite it in, "
           f"wait for its PASS, then cite its id on a first prompt line `claim_ids: <ids>` or under `## Claims` (not {cid}).")
    return cause, fix


def _yaml_gap_detail(typ, to_dispatch, to_decide, to_wait=()):
    """The detail line of the F-10 deny: what is missing and the exact next action for each part (the dispatcher call for a text that has no
    audited claim, the `claim-decisions` ladder block of the main thread for a claim that rests undecided, the wait for a claim whose audit
    or fix is still open)."""
    parts = [f"dispatch to {typ}: the plan claim files (claims/plan-*.yaml) name {len(to_dispatch) + len(to_decide) + len(to_wait)} unsatisfied claim(s) (each text needs a live PASS, a CORRECTED claim ending in a live PASS, a REFUTED claim with ref, or DEFERRED)."]
    if to_decide:
        parts.append(f"Claim(s) {', '.join(to_decide)} rest without a decision: main records one `claim-decisions` ladder block for them at "
                     "its next stop (a subagent names the ids in its return). If a replacement claim exists (PASS or in audit), main decides fix-full "
                     "with successor=<replacement id>; this check then passes once that replacement is PASS.")
    drifted = [x for x in to_wait if _DRIFT_WAIT_RE.match(x)]
    to_wait = [x for x in to_wait if x not in drifted]
    if drifted:
        parts.append(f"Claim(s) {', '.join(drifted)} lost standing: a PASS does not survive a change of its evidence file before it is cited; "
                     "register a fresh claim with the same text under a new label whose evidence stays unchanged.")
    if to_wait:
        parts.append(f"Claim(s) {', '.join(to_wait)} lack an accepted end: let the open audit or fix finish, or close by an accepted end.")
    if to_dispatch:
        parts.append(f"No audited claim for: {_one_line('; '.join(to_dispatch), 160)}: run claim-audit-dispatcher with these claims "
                     "(amended with a reason when an earlier version failed).")
    return " ".join(parts)


def classify_step(payload):
    """The downstream type of a call this hook decides, else None: an `Agent` or `Task` call whose `tool_input.subagent_type` is a
    string in `downstream_known` (exact comparison: a padded or re-cased name is not in the list). Total."""
    if not isinstance(payload, dict) or payload.get("tool_name") not in ("Agent", "Task"):
        return None
    ti = payload.get("tool_input")
    st = ti.get("subagent_type") if isinstance(ti, dict) else None
    return st if isinstance(st, str) and st in S.schema()["downstream_known"] else None


def blocking_why(c):
    """Why the fold counts claim `c` in the blocking class: the first true of the declared flag, the root-cause kind, a guarded
    downstream, irreversibility, an inherited floor of 3 and a grade of 3 in a resting state (`grade_3_<state>`), else the sticky
    inherited criticality (`critical`). The operator's reading of one deny (`step_denies_for_review`)."""
    if c.declared_crit:
        return "declared_critical"
    if c.claim_kind == "root_cause":
        return "claim_kind_root_cause"
    if c.downstream in S.schema()["guarded_downstream_set"]:
        return "guarded_downstream"
    if c.irrev:
        return "irreversible"
    if c.sev_floor == 3:
        return "inherited_floor_3"
    if c.sev == 3 and c.state in F.BLOCK_STATES_S3:
        return f"grade_3_{c.state}"
    return "critical"


def _own_texts(c):
    """The `S.norm_text` texts of one claim: the current one and the text of every earlier revision (`history`, kept at each amendment). Total."""
    out = [S.norm_text(c.text)]
    for e in getattr(c, "history", None) or []:
        if isinstance(e, dict) and "text" in e:
            out.append(S.norm_text(e["text"]))
    return out


def _claim_texts_of(c, claims=None):
    """R1-w7fixa-1, R2-w7review2a-2: the `S.norm_text` texts a claim has had: the current one and the text of every earlier revision (`history`, kept at each
    amendment), so a claim that was amended after it was written into a claim YAML file still matches; with `claims` (the fold's claims by id) also the texts of
    its predecessor chain (`predecessor`: the superseded PASS it corrects, which the file may still hold), at most `C5_lineage_cap` steps and never a claim twice
    (a cycle ends the walk). Total."""
    out = _own_texts(c)
    if not isinstance(claims, dict):
        return out
    seen, cur = {id(c)}, c
    for _ in range(S.const("C5_lineage_cap")):
        pid = getattr(cur, "predecessor", None)
        nxt = claims.get(pid) if isinstance(pid, str) else None
        if nxt is None or id(nxt) in seen:
            break
        seen.add(id(nxt))
        out += _own_texts(nxt)
        cur = nxt
    return out


def step_blockers(fold, typ, own=None, own_tasks=None):
    """The claims that gate a dispatch to `typ`, in creation order: `S.holds_dispatch(typ)`, not closed, `downstream == typ`, in the blocking class. `own` is
    the set of `S.norm_text` claim texts of the task's claim YAML file(s) (`claims/*.yaml`), or None when the task has none (or none with a claim, or an unreadable file):
    with a set, a claim none of whose texts (current, earlier revisions, and predecessor chain) is in it (or whose non-empty `Claim.task` resolves outside `own_tasks`)
    is another task's claim and holds nothing, except a taskless session claim (`Claim.task == ""`), which holds every dispatch of its type in its session whatever the task. Total."""
    if not S.holds_dispatch(typ):
        return []
    return [c for c in fold.claims.values()
            if c.state not in F.CLOSED and isinstance(c.downstream, str) and c.downstream == typ and fold.blocking(c)
            and _blocker_in_scope(c, fold.claims, own, own_tasks)]


def _one_line(x, n):
    s = " ".join(str(x).split())
    return s if len(s) <= n else s[:max(0, n - 3)].rstrip() + "..."


def step_lines(typ, blockers):
    """`(detail line, blocker lines)` of a deny message: the detail names the type and the count, then one line per blocker
    `<claim id> (<state>, <cause>, reversible or irreversible)` clipped to one line, at most `ladder_notice_claims_max` of them and
    one omission line for the rest."""
    n_max = S.const("ladder_notice_claims_max")
    lines = [f"{_one_line(c.claim_id, ID_MAX_CHARS)} ({c.state}, {_one_line(c.cause or 'none', CAUSE_MAX_CHARS)}, "
             f"{'irreversible' if c.irrev else 'reversible'})" for c in blockers[:n_max]]
    if len(blockers) > n_max:
        lines.append(f"({len(blockers) - n_max} more blocking claim(s) not listed)")
    return f"dispatch to {typ}: {len(blockers)} blocking claim(s) hold it", lines


def _wait_variant(c, now):
    """Classify a non-decidable blocker for `step_wait` variant selection with precedence:
    decided (0) > REGISTERED (1) > PENDING no-launch (2) > PENDING vote-launch (3), else (4, None). Total."""
    if c.state == "AWAITING_MAIN" and c.decided in ("fix-full", "fix-staged", "hold-step"):
        return 0, "decided"
    if c.state == "REGISTERED":
        return 1, "registered"
    if c.state == "PENDING":
        if not c.votes.get(c.round):
            return 2, "pending_no_launch"
        rnd_opened = c.opened.get(c.round)
        if isinstance(rnd_opened, (int, float)) and now < rnd_opened + S.const("T2_round_s"):
            return 3, "pending_vote"
    return 4, None


def _step_wait_tail(fold, typ, deny, session, now):
    """Tail lines for `step_wait`, ordered by variant precedence (`decided > REGISTERED > PENDING no-launch > PENDING vote-launch`),
    with `hold_until` (reversible open/opening holds only), round deadline or replacement summary, and by-id dispatch prompt."""
    n_max = S.const("ladder_notice_claims_max")
    t3 = S.const("T3_hold_step_s")
    t2 = S.const("T2_round_s")
    ordered = sorted(deny, key=lambda pair: _wait_variant(pair[0], now)[0])
    lines = []
    for c, st in ordered[:n_max]:
        cid_s = _one_line(c.claim_id, ID_MAX_CHARS)
        cause_s = _one_line(c.cause or "none", CAUSE_MAX_CHARS)
        irrev_s = "irreversible" if c.irrev else "reversible"
        lines.append(f"{cid_s} ({c.state}, {cause_s}, {irrev_s})")
        if not c.irrev and st in ("none", "open"):
            opened = now if st == "none" else c.step[typ]["opened"]
            lines.append(f"  hold_until: {_utc(opened + t3)} (claim_funnel.py status {cid_s})")
        elif c.irrev:
            lines.append("  hold: irreversible (stays denied until the claim closes)")
        else:
            lines.append("  hold: dropped (stays denied until the claim closes)")
        _rank, variant = _wait_variant(c, now)
        if variant == "decided":
            lines.append(f"  decided ({c.decided}): register a replacement claim through claim-audit-dispatcher with the same downstream agent")
        elif variant == "registered":
            lines.append("  no round is open for it; launch the dispatcher again or decide")
            lines.append(f"  by-id dispatch prompt for {cid_s}:")
            lines.extend(G.dispatch_prompt(fold, [c.claim_id], session).split("\n"))
        elif variant == "pending_no_launch":
            rnd_opened = c.opened.get(c.round)
            end_ts = (rnd_opened if isinstance(rnd_opened, (int, float)) else now) + t2
            lines.append(f"  no vote launch recorded for round {c.round}; at {_utc(end_ts)} it becomes UNRESOLVED and decidable")
        elif variant == "pending_vote":
            rnd_opened = c.opened.get(c.round)
            end_ts = (rnd_opened if isinstance(rnd_opened, (int, float)) else now) + t2
            lines.append(f"  a round is running; it ends by {_utc(end_ts)}")
        elif c.state == "PENDING":
            rnd_opened = c.opened.get(c.round)
            end_ts = (rnd_opened if isinstance(rnd_opened, (int, float)) else now) + t2
            lines.append(f"  pending round {c.round}; deadline {_utc(end_ts)}")
    if len(ordered) > n_max:
        lines.append(f"({len(ordered) - n_max} more blocking claim(s) not listed)")
    return lines


def _g4_options(fold, claims):
    """Union of `fold.decision_options(c)` across `claims` in schema enum order."""
    order = S.schema()["enums"]["decision_option"]
    opts = {o for c in claims for o in fold.decision_options(c)}
    return sorted(opts, key=lambda o: order.index(o) if o in order else len(order))


def _deny_with_text(ctx, kind, cause, fix, head_extra=(), tail=(), specs=()):
    """Build a contract deny message using explicit `cause` and `fix` sentences (for schema-keyed variants)."""
    text = S.contract_message(ctx.hook, "denied", kind, cause, fix, head_extra, tail)
    return ctx.finish(
        {"decision": "deny", "kind": kind, "text": text, "system": None},      # no user-only copy
        specs,
    )


def _pin_specs(fold, ids, owner, now):
    """First-allow `pass_pinned` specs for cited, standing, unpinned PASS claims with recorded `evidence_hash`."""
    specs, seen = [], set()
    for cid in ids:
        if cid in seen:
            continue
        seen.add(cid)
        c = fold.claims.get(cid)
        if c is not None and getattr(c, "evidence_hash", None) and not getattr(c, "pinned", False):
            specs.append(("pass_pinned", cid, owner, {}, now))
    return specs


def _f13c_text(texts, env):
    """The gate-defect line of a step deny: a headless run (`LAIATH_HEADLESS_GOAL=1` in `env`, None: the process environment) has no
    user to ask, so it gets the flag command; an interactive run is told to ask the user."""
    e = env if env is not None else os.environ
    key = "step_f13c_headless" if e.get("LAIATH_HEADLESS_GOAL") == "1" else "step_f13c"
    return texts[key].format(slice=SLICE)


def step_decision(payload, rows, fold, now, ks=None, env=None, root=None):
    """The decision of one hooked call (see the module text). `ks` is `kill_switch_eval(root, "S4")`, a triple `(off, source,
    wanted)` (None: no switch); `root` the project root the hook entry resolved for the ledger (None: `cwd_project_root(payload cwd)`, a walk of the real
    path of the payload cwd that never reads CLAUDE_PROJECT_DIR, R1-ca2-4, R2-ca2r2-1, R2-ca2r2-5); `env` the environment `CLAIM_GATE_PROVE` is read from (None: the process environment)."""
    typ = classify_step(payload)
    if typ is None or not L.session_ok(payload.get("session_id")) or not S.finite_number(now):
        return dict(G.ALLOW), []
    off, _why, wanted = ks if ks else (False, "", [])
    if off:                                            # an honoured kill switch always wins; the HOLD rows stay derived by the fold
        return dict(G.ALLOW), L.kill_switch_specs(rows, wanted)
    verdict, cb = L.chain_break_gate(fold, payload.get("session_id"), "step", rows, root, env, SLICE)
    if verdict == "allow":                             # a hash-chain break: the rows may be forged, nothing rests on them; bounded and recorded (DR-F2)
        return dict(G.ALLOW), cb
    ctx = G.Ctx(payload, rows, fold, now, None, None, env, TOOL)
    ctx.hook = "claim-step-gate"
    if verdict == "deny":                              # the bound `chain_break_failopen_max` is spent: a plain deny
        return ctx.deny("chain_break_denied")
    ctx.slice_id = SLICE                               # S4's gap rows carry `slice` and are seen only by S4 (R1-B-1, DR-S4-27)
    ctx.extra.extend(L.kill_switch_specs(rows, wanted))      # an invalid value is recorded once, in the decision's append
    if not ctx.call:
        ctx.field_gap("tool_use_id")                   # no `call` is written (DR-S4-5), the gap is the canary's signal for the field
    lazy = L.write_due_rows(fold, now, rows) + L.lazy_step_specs(fold, now, rows)
    root_dir = root or cwd_project_root(payload.get("cwd"))   # R1-ca2-4: the project root the hook entry resolves for the ledger (passed in, else a walk of the real payload cwd, never the environment), whatever directory the call runs in
    # F-4: a task with claim YAML files holds a dispatch only for its own claims (plus taskless claims). The task is the one this session's pointer names, never one the prompt names: a
    # blocked decision reads no prompt (listing a blocker id or a claim path in the prompt never weakens a hold).
    own_sets = _task_claim_sets({"tool_input": {}}, root_dir, read_prompt=False)
    own_info = own_sets["own"]
    own_unreadable = any(unreadable for _l, _t, unreadable in own_info)
    own_texts = None if own_unreadable else (
        {S.norm_text(t) for _l, texts, _u in own_info for t in texts} or None)
    own_tasks = None if own_unreadable else (root_dir, own_sets["visited_dirs"], own_sets["own_ids"])
    own_filter_src = "filter: none (no claim file): every claim of this session" if own_texts is None else own_sets["filter_src"]
    blockers = step_blockers(fold, typ, own_texts, own_tasks=own_tasks)
    if blockers and own_texts is None and not own_unreadable:                 # a task with no claim YAML file yet is not held by a claim another task owns
        foreign, foreign_src = _foreign_scope(root_dir)
        if foreign is not None:
            blockers = [c for c in blockers if not foreign(c, fold.claims)]
            own_filter_src = foreign_src
    deny = [(c, st) for c in blockers for st in (F.Fold.step_effective(c, typ),) if st != "released"]
    if not deny:                                       # rows 1 and 2: no blocker for this type, or every HOLD of one is released
        # The null check (claims are mandatory) is default-on for the types of `null_check_types` (no env switch).
        # A dispatch to any other `downstream_known` type (scope, plan, ...) outside `hold_types` and `null_check_types` is neither held by a blocker nor null-checked (informational label only).
        if typ not in S.schema()["null_check_types"]:
            return ctx.allow(lazy)
        ti = payload.get("tool_input", {}) if isinstance(payload, dict) else {}
        prompt = ti.get("prompt", "") if isinstance(ti, dict) else ""
        if not isinstance(prompt, str):                # R1-ca2-8: a prompt that is no string is an empty prompt (the null check denies it, nothing raises)
            prompt = ""
        # G6: a claim id allows only when its claim is PASS, not superseded and for THIS type (`pass_ids_for`, the S7 standing predicate).
        standing_ids = PG.pass_ids_for(fold, typ, limit=len(fold.claims) + 1)
        sets = _task_claim_sets(payload, root_dir, read_prompt=True)
        filter_src = sets["filter_src"]
        own_files = sets["own"]
        null_files = sets["null"]
        null_by_task = sets["null_by_task"]
        missing_plan = sets["missing_plan"]
        null_tasks = (root_dir, sets["visited_dirs"], sets["own_ids"])

        def _citation_note():
            """Why a `claim_ids:` line of the prompt was not counted, when the detail names none: a header that is not the first non-blank
            line cites nothing; in a `covers_wp` task (`bound`) a header is not accepted for implement. Empty when neither applies."""
            if not prompt:
                return ""
            if C.has_header(prompt):
                if typ == "implement" and any(
                        c.downstream == "implement" and S.covers_tokens(c.decl.get("covers_wp")) is not None
                        and _not_foreign_stamped_task(c, null_tasks) for c in fold.claims.values()):
                    return ("the `claim_ids:` header is not counted in a task whose claims carry covers_wp: only the `## Claims` of the "
                            "wp/ or fix/ brief the prompt names counts")
                return ""
            for n, line in enumerate(prompt.split("\n"), 1):
                m = re.match(r"\s*claim_ids\s*:(.*)$", line, re.I)
                if m:
                    try:                                       # `passed_ids` is bound only after the early plan-file denials
                        standing_here = passed_ids
                    except NameError:
                        standing_here = None
                    per = ", ".join(
                        f"{i} ({PG._claim_reason(fold.claims.get(i), typ) or (NOT_LISTED if standing_here is not None and i not in standing_here else 'standing PASS, not counted because of the line position')})"
                        for i in sorted(set(CLAIM_ID_RE.findall(m.group(1))))[:6]) or "no id"
                    return (f"a `claim_ids:` line at prompt line {n} is not the first non-blank line, so it cites nothing "
                            f"(its ids: {per}); move it to line 1 (a claim_ids: header is line 1 of the dispatch prompt)")
            return ""

        def _deny_null(detail, drift=None):
            note = _citation_note()
            if note and not any(k in detail for k in ("not the first non-blank line", "not counted in a task", "claim_ids line is not accepted", "`claim_ids:` line cites")):
                detail = f"{detail}; {note}"
            if not S.combo_proved(ctx.caller, TOOL, env):
                res, gap = ctx.unproved()
                return res, lazy + gap
            rows_ = [("step_denied", None, ctx.owner, {"type": typ, "blockers": [], "standing": True, "caller": ctx.caller, "kind": "step_null_claims"}, now)]
            if drift is not None:                      # the verdict and NEXT lines name the drifted claim, its changed file and the one action
                cause_d, fix_d = _drift_text(drift[0], drift[1], typ)
                return _deny_with_text(ctx, "step_null_claims", cause_d, fix_d, [f"{detail}; {filter_src}"], (), lazy + rows_)
            return ctx.deny("step_null_claims", [f"{detail}; {filter_src}"], (), lazy + rows_)

        if typ == "implement":
            def _wd_only_beside_claims(label, unrd):    # a readable withdraw-only file beside a plan file of the same task that holds texts
                if unrd:
                    return False
                task = label.rsplit("/claims/", 1)[0]
                if not any(texts for l2, texts, _u in null_files if l2 != label and l2.rsplit("/claims/", 1)[0] == task):
                    return False
                for cand in (label, os.path.join(".laiath", label)):
                    try:
                        with open(os.path.join(root_dir, cand), "r", encoding="utf-8") as f:
                            return re.search(r"^\s*withdraw\s*:", f.read(), re.M) is not None
                    except (OSError, UnicodeError, TypeError):
                        continue
                return False
            empty = [label for label, texts, unrd in null_files if not texts and not _wd_only_beside_claims(label, unrd)]
            if empty:                                  # `claims: []` or withdraw-only file is no claim (nor is an unreadable file)
                return _deny_null(f"dispatch to {typ}: {', '.join(empty)} holds no claim. A claim is mandatory: write the "
                                  "atomic claims into claims/plan-<slug>.yaml and register them with CLAIMS-YAML: until each is PASS.")
            if missing_plan:
                return _deny_null(f"dispatch to {typ}: {', '.join(missing_plan)} has no plan claim file (claims/plan-*.yaml). "
                                  "A claim is mandatory: write the atomic claims of the task into claims/plan-<slug>.yaml and register them with CLAIMS-YAML:, "
                                  f"or run python .laiath/scripts/claim_files_migrate.py {missing_plan[0]} if this task predates the per-batch layout.")
            by_text = _by_text_map(fold, own_tasks=null_tasks)
            all_withdrawn_tasks = [
                t_rel for t_rel, items in null_by_task.items()
                if (t_texts := [t for _l, texts, _u in items for t in texts])
                and all(_is_withdrawn_text(by_text, t) for t in t_texts)
            ]
            if all_withdrawn_tasks:
                return _deny_null(f"dispatch to {typ}: {', '.join(all_withdrawn_tasks)} holds no claim. A claim is mandatory: write the "
                                  "atomic claims into claims/plan-<slug>.yaml and register them with CLAIMS-YAML: until each is PASS.")
            gaps = ([], [], [])
            for _rel, texts, _unrd in null_files:      # F-10: each claim of every plan claim file needs a satisfied end
                for part, found in zip(gaps, _yaml_claim_gaps(fold, texts, root_dir, own_tasks=null_tasks)):
                    part.extend(x for x in found if x not in part)
            if any(gaps):
                dm = next((m for m in (_DRIFT_WAIT_RE.match(x) for x in gaps[2]) if m), None)
                return _deny_null(_yaml_gap_detail(typ, *gaps), (dm.group(1), dm.group(2).split(", ")) if dm else None)

        own = set()
        if own_files:                                  # a PASS id must be one of this task's own claims (`claims/*.yaml`)
            if any(unrd for _l, _t, unrd in own_files):
                passed_ids = set()
            else:
                own = {S.norm_text(t) for _rel, texts, _u in own_files for t in texts}
                passed_ids = {
                    i for i in standing_ids
                    if _not_foreign_stamped_task(fold.claims[i], null_tasks)
                    and any(x in own for x in _claim_texts_of(fold.claims[i], fold.claims))
                }
        else:
            passed_ids = set(standing_ids)

        bound = (
            typ == "implement"
            and bool(own_files)
            and any(
                c.downstream == "implement"
                and S.covers_tokens(c.decl.get("covers_wp")) is not None
                and _not_foreign_stamped_task(c, null_tasks)
                and any(x in own for x in _claim_texts_of(c, fold.claims))
                for c in fold.claims.values()
            )
        )

        drifted_unpinned = {}
        for cid in list(passed_ids):
            c = fold.claims[cid]
            if not getattr(c, "pinned", False):
                drifted = _drifted_paths(c, root_dir)
                if drifted:
                    passed_ids.remove(cid)
                    drifted_unpinned[cid] = drifted

        def _drift_for(ids):
            """`(cid, paths)` of the first listed id whose PASS lost standing by evidence drift, else None."""
            return next(((i, drifted_unpinned[i]) for i in ids if i in drifted_unpinned), None)

        def _reasons(ids):
            """`c3 (<reason>)` per id that gives no standing for `typ`: unknown, not PASS, superseded, for another agent type,
            drifted before pin, or PASS but not listed in this task's claim files (`claims/*.yaml`)."""
            out = []
            for i in ids:
                why = PG._claim_reason(fold.claims.get(i), typ)
                if why is None and i in drifted_unpinned:
                    why = f"evidence drifted: {', '.join(drifted_unpinned[i])}"
                elif why is None:
                    why = NOT_LISTED
                out.append(f"{i} ({why})")
            return ", ".join(out)

        def _allow_cited(cited):
            standing_cited = [i for i in cited if i in passed_ids]
            pin = _pin_specs(fold, standing_cited, ctx.owner, now)
            drift_notes = []
            seen_n = set()
            for cid in standing_cited:
                if cid in seen_n:
                    continue
                seen_n.add(cid)
                c = fold.claims[cid]
                if getattr(c, "pinned", False):
                    drifted = _drifted_paths(c, root_dir)
                    if drifted:
                        drift_notes.append(f"{cid}: evidence drifted after pin: {', '.join(drifted)}")
            res, specs = ctx.allow(lazy + pin)
            if drift_notes:
                res = dict(res, notes=drift_notes)
            return res, specs

        # R1-r6-1 (CL-9): the citation is read by `_claim_cite.cited_ids`, the parser the pass gate uses: a first-line `claim_ids:` header decides
        # alone, else the `## Claims` ids of the positive briefs; at most `cite_cap` ids. An id anywhere else in the prompt cites nothing.
        # In a `bound` task (claims carry `covers_wp`), `implement` ignores a `claim_ids:` header when a positive brief is named and denies it
        # when none is; every positive brief must have at least one standing bound id whose `covers_wp` matches its WP keys.
        briefs = _extract_brief_claims(payload, root_dir)
        cap = S.const("cite_cap")
        if bound:
            pos_briefs = [b for b in briefs if b[1] == "positive"]
            if C.has_header(prompt) and not pos_briefs:
                return _deny_null(f"dispatch to {typ}: the claim_ids line is not accepted in a task whose claims carry covers_wp; "
                                  "name the wp/ or fix/ brief")
            ids, problem = C.cited_ids("", briefs) if pos_briefs else ([], "no_header")
        else:
            ids, problem = C.cited_ids(prompt, briefs)
        if problem == "bad_header":
            return _deny_null(f"dispatch to {typ}: the `claim_ids:` line or the briefs' `## Claims` citation is malformed or names more than {cap} "
                              f"ids (`cite_cap`); cite at most {cap} PASS claim ids for {typ} in one of the two forms")
        if not bound and C.has_header(prompt):         # the header decides: one standing id of it allows
            if any(i in passed_ids for i in ids):
                return _allow_cited(ids)
            return _deny_null(f"dispatch to {typ}: the `claim_ids:` line cites {_reasons(ids) if ids else 'no claim'}: none gives standing for {typ}; "
                              "cite a PASS claim for this agent type")
        negatives = []
        for brief_path, brief_status, brief_text in briefs:
            if brief_status == "negative":             # G5, N3 (UD-1): "No claim declared: ..." is not an allow, it has to be a registered claim
                negatives.append(brief_path)
            elif brief_status == "positive":           # F-2: each claim id of the brief needs a PASS row for this type
                b_ids = sorted(set(CLAIM_ID_RE.findall(brief_text)))
                bad = [i for i in b_ids if i not in passed_ids]
                if not b_ids:
                    return _deny_null(f"dispatch to {typ}: brief '{brief_path}' has a ## Claims section with no claim id (form c<number>); "
                                      "list the ids of PASS claims for this agent type", _drift_for(sorted(drifted_unpinned)))
                if bad:
                    return _deny_null(f"dispatch to {typ}: brief '{brief_path}' names claim(s) {_reasons(bad)} that give no standing for {typ}; "
                                      "run claim-audit-dispatcher for them first", _drift_for(bad))
                if bound:
                    keys = C.brief_wp_keys(brief_path, C.read_brief(brief_path, root_dir))
                    if not any(
                        (toks := S.covers_tokens(fold.claims[i].decl.get("covers_wp"))) is not None
                        and C.covers(toks, keys)
                        for i in b_ids
                    ):
                        ids_desc = ", ".join(
                            f"{i} (covers_wp {fold.claims[i].decl.get('covers_wp') or 'none'})"
                            for i in b_ids
                        )
                        return _deny_null(
                            f"dispatch to {typ}: brief '{brief_path}' (WP keys {', '.join(keys)}) "
                            f"has no standing id whose covers_wp matches; its ids: {ids_desc}"
                        )
        if ids:
            return _allow_cited(ids)
        if negatives:
            return _deny_null(f"dispatch to {typ}: brief '{negatives[0]}' says no claim and holds no registered claim id. A 'no claim' statement is "
                              "itself a claim: register it with claim-audit-dispatcher (what was checked and why no more claims are needed), "
                              "then list its PASS id (form c<number>) in the brief's ## Claims section.")
        if briefs:
            return _deny_null(f"dispatch to {typ}: brief '{briefs[0][0]}' has a missing or empty ## Claims section; "
                              "add '## Claims' with the PASS claim ids (c<number>) for this agent type", _drift_for(sorted(drifted_unpinned)))
        wrong = sorted(set(CLAIM_ID_RE.findall(prompt)))
        if wrong:
            return _deny_null(f"dispatch to {typ}: the prompt names {_reasons(wrong)} outside a citation; an id in the prompt body cites nothing. "
                              "Cite a PASS claim for this agent type on a first prompt line `claim_ids: c1,c2`, or name a wp/ or fix/ brief with a ## Claims section")
        return _deny_null(f"dispatch to {typ}: no PASS claim id (form c<number>) for {typ} in the prompt or brief; "
                          "cite one from the ledger, or name a wp/ or fix/ brief with a ## Claims section", _drift_for(sorted(drifted_unpinned)))
    if not S.combo_proved(ctx.caller, TOOL, env):      # DR-S4-1: a deny reaching no caller is not enforced, so nothing it writes is
        res, gap = ctx.unproved()
        return res, lazy + gap
    standing = any(st == "dropped" for _c, st in deny)
    decidable = any(F.Fold.decision_open(c) for c, _st in deny)      # a decided claim that waits for its fix takes no second decision (DR-S4-26)
    kind = "step_wait" if not decidable else ("step_dropped" if standing else "step_hold") + ("_sub" if ctx.caller == "subagent" else "")
    ids = [c.claim_id for c, _st in deny]
    rows_ = [("step_denied", ids[0], ctx.owner,
              {"type": typ, "blockers": ids[:BLOCKERS_ROW_MAX], "standing": standing, "caller": ctx.caller, "kind": kind}, now)]
    rows_ += [("hold_opened_step", c.claim_id, ctx.owner, {"type": typ, "source": "deny"}, now) for c, st in deny if st == "none"]
    detail, tail = step_lines(typ, [c for c, _st in deny])
    taskless = any(getattr(c, "task", None) == "" for c, _st in deny)
    suffix = f"{own_filter_src} (taskless session claim: names no task)" if taskless else own_filter_src
    detail = f"{detail}; {suffix}"
    texts = S.schema()["text"]
    has_reversible_open = any(not c.irrev and st in ("none", "open") for c, st in deny)
    outlasts = any(c.irrev or st == "dropped" for c, st in deny)
    head_extra = [detail] + ([_f13c_text(texts, env)] if outlasts else [])
    if kind == "step_wait":
        tail = _step_wait_tail(fold, typ, deny, ctx.session, now)
        ordered = sorted(deny, key=lambda pair: _wait_variant(pair[0], now)[0])
        active = [(c, _wait_variant(c, now)[1]) for c, _st in ordered if _wait_variant(c, now)[1] is not None]
        if not active:
            return ctx.deny(kind, [detail], tail, lazy + rows_)
        cause = S.schema()["deny_text"]["step_wait"][0]
        top_c, top_v = active[0]
        extra = [detail]
        if top_v == "decided":
            parts = texts["step_wait_decided"]
            fix = parts[0]
            extra.extend(parts[1:])
        elif top_v == "registered":
            fix = texts["step_wait_registered"]
        elif top_v == "pending_no_launch":
            rnd_opened = top_c.opened.get(top_c.round)
            dl = _utc((rnd_opened if isinstance(rnd_opened, (int, float)) else now) + S.const("T2_round_s"))
            fix = texts["step_wait_pending_no_launch"].format(round=top_c.round, deadline=dl)
        else:
            rnd_opened = top_c.opened.get(top_c.round)
            dl = _utc((rnd_opened if isinstance(rnd_opened, (int, float)) else now) + S.const("T2_round_s"))
            fix = texts["step_wait_pending_vote"].format(deadline=dl)
        if has_reversible_open:
            extra.append(texts["step_hold_until"])
        if outlasts:
            extra.append(_f13c_text(texts, env))
        return _deny_with_text(ctx, kind, cause, fix, extra, tail, lazy + rows_)
    if kind == "step_hold":
        decidable_claims = [c for c, _st in deny if F.Fold.decision_open(c)]
        if (decidable_claims and all(c.state in ("UNRESOLVED", "ORPHANED") for c in decidable_claims)
                and not any(c.state in ("REGISTERED", "PENDING") for c, _st in deny)):
            opts = _g4_options(fold, decidable_claims)
            opts_str = ", ".join(opts) if opts else "fix-full, fix-staged, hold-step"
            cause = S.schema()["deny_text"]["step_hold"][0]
            parts = texts["step_hold_unresolved"]
            fix = parts[0].format(options=opts_str)
            extra = [detail] + list(parts[1:]) + ([texts["step_hold_until"]] if has_reversible_open else []) + (
                [_f13c_text(texts, env)] if outlasts else [])
            return _deny_with_text(ctx, kind, cause, fix, extra, tail, lazy + rows_)
    return ctx.deny(kind, head_extra, tail, lazy + rows_)
