#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PreToolUse Task/Agent hook (R9): an `implement` dispatch must cite exactly
one registered work-package brief via a `WP-BRIEF: <path>` line.

In headless sessions (LAIATH_HEADLESS_GOAL=1) every other design/validate/debug/
check dispatch must cite exactly one registered, non-cancelled `SUBTASK: t<N>`
line so the ledger counts every step (plan.md section R3.2).

A Build+ULT stage brief (`WP-BUILD-ULT*.md`) whose ULT row (U1 included, no row is exempt) has `est_min >= 4`
and no `deferred: main` marker is denied with id `stage-long-row`: scope is fixed at dispatch, so main splits
such a row into its own `executor` item and marks it `deferred: main` (docs/harness/executor-vs-runner.md).

Decision table: plan.md section R2.3. Fails open (exit 0) on any error.

Deny output: `permissionDecisionReason` holds what was rejected plus the exact commands /
next steps (this is what Claude reads); `systemMessage` is a short plain notice for the user.
"""

import glob
import json
import os
import re
import subprocess
import sys

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(
            sys.stdout.detach(), encoding="utf-8", errors="replace"
        )

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_HERR_IMPORT_ERR = None
try:
    import _hook_errors as _herr
except Exception as _e:  # imported by subtask-autoclose: never exit at module level
    _herr = None
    _HERR_IMPORT_ERR = f"{type(_e).__name__}: {_e}"


def is_plan_type(t):
    """Fallback when _agent_types is missing (a temp-root copy of this hook): the plan family by name prefix."""
    return isinstance(t, str) and t.split("-")[0] == "plan"


PLAN_TYPES = ("plan",)
try:
    from _agent_types import PLAN_TYPES, is_plan_type  # noqa: F811 (the fallback above covers an import failure)
except Exception:  # imported by subtask-autoclose: never exit at module level
    pass


def _no_ledger_location(e):
    """True for the SubtasksError that says no ledger location resolves (no $LAIATH_SUBTASKS_FILE, no active task)."""
    return type(e).__name__ == "SubtasksError" and str(e).startswith("Cannot resolve a subtasks ledger location")


def _note(e):
    """No ledger location is a normal state of a session, not a hook error: stay silent at every call site (45 rows
    came from the sites that call `_note` directly). A corrupt ledger (ValueError) or any other error is still noted."""
    if _no_ledger_location(e):
        return
    if _herr is not None:
        _herr.record_hook_error("implement-dispatch-gate", e, None, "note")


def _note_ledger(subtasks, e):
    _note(e)


HERE_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BRIEF_RE = re.compile(r"^\s*WP-BRIEF:\s*\S*?(\.laiath/tasks/[\w.-]+/wp/[\w.+-]+\.md)\s*$", re.M)
TASK_RE = re.compile(r"\.laiath/tasks/([\w.-]+)/")
# Build+ULT stage brief basename (full match): the stage runs commands and carries a `Files:` line, not a `## Files` section.
STAGE_BRIEF_RE = re.compile(r"^WP-BUILD-ULT(?:-[\w.-]+)?\.md$")
EST_RE = re.compile(r"^\s*est_calls:\s*(\d+)", re.M)
SUBTASK_RE = re.compile(r"^\s*SUBTASK:\s*(t\d+)\s*$", re.M)
FACTS_RE = re.compile(r"^##\s+Facts \(level 2\)\s*$", re.M)
H2_RE = re.compile(r"^##\s", re.M)
FILES_HEAD_RE = re.compile(r"^##\s+Files\s*$", re.M)
PATH_RE = re.compile(r"`([\w./-]+\.\w+)`")
REEST_RE = re.compile(r"^\s*Re-estimate(?:\s*\(final\))?:\s*(\d+)", re.M)
REEST_FINAL_RE = re.compile(r"^\s*Re-estimate\s*\(final\):\s*(\d+)", re.M)
GRAPH_EXP_RE = re.compile(r"\bexp-[\w-]+")
L2_HINT_RE = re.compile(r"\blevel[- ]2\b|fact card|Facts \(level 2\)", re.I)
SKIP_RE = re.compile(r"^\s*LEVEL2-SKIP:\s*(.{15,})", re.M)
SPLIT_RE = re.compile(r"^[ \t]*(?:[-*>][ \t]+)?SPLIT[ \t]*->", re.M)  # a directive line; prose quoting `SPLIT ->` mid-line does not match
PLAN_MAX_BYTES = 100 * 1024
PLAN_DID_RE = re.compile(r"(?<![\w/.-])d-[a-z0-9]+(?:-[a-z0-9]+)*")
ADHOC_RE = re.compile(r"^\s*AD-HOC-SWEEP:\s*(.{15,})", re.M)
GRAPH_JSON_RE = re.compile(r"debug-graph(?:-\d+)?\.json")
TIER_FULL_RE = re.compile(r"--tier\s+(?:full|all|tier1|tier2)\b")
GRAPH_REF_RE = re.compile(r"experiment\s+(\S+)\s+in\s+(\S*debug-graph(?:-\d+)?\.json)")
TASK_TYPE_RE = re.compile(r"^task_type:\s*(.+)$", re.M)
REDTEAM_OK_RE = re.compile(r"^(?:DEMAND|OK) ", re.M)
REDTEAM_FAILED_RE = re.compile(r"^REDTEAM-FAILED \S.{14,}", re.M)
M1_TYPES = frozenset(("FE", "ME", "BF", "PO"))
RA_HEADING_RE = re.compile(r"^##[ \t]+(?:\d+(?:\.\d+)*\.?[ \t]+)?Runtime assumptions[ \t]*$", re.M | re.I)
RA_FENCE_RE = re.compile(r"^```ya?ml[^\n]*\n(.*?)^```[ \t]*$", re.M | re.S)
RT_OPEN_RE = re.compile(r"^RT-OPEN (\S+) (plan|unrun)(?:[ \t]+(\S.*?))?[ \t]*$", re.M)
SUBTASK_AGENTS = frozenset(tuple(PLAN_TYPES) + (
    "research", "runner", "executor", "debug", "check", "red-team", "task-done-audit", "profiling",
    "kernel-design-impl", "kernel-implement", "kernel-perf-optimization", "scope"))
TASK_PATH_RE = re.compile(r"\.laiath/tasks/([\w.-]*[\w])")
WP_BASENAME_RE = re.compile(r"^WP[\w.+-]*\.md$")
FIX_VERIFY_RE = re.compile(r"^\s*FIX-VERIFY:\s*(.+)$", re.M)
HEAD_FLAG_RE = re.compile(r"--tier|--stale|--remaining")
PREP_TIER_RE = re.compile(r"--tier(?:\s+|=)prep\b")
ULT_HEAD_RE = re.compile(r"^##\s+ULT\b", re.M)
ULT_ROW_RE = re.compile(r"^\|\s*(U\d+)\s*\|.*$", re.M)
DOC_PATH_RULE = ("Paths: a research report is `<task>/scope/research-<name>.md`; design docs go under the task dir, "
                 "never `.laiath/docs/design/`.")
LEDGER_REMINDER = ('Ledger: every subagent dispatch carries one `SUBTASK: tN` line; reuse the item registered for this dispatch '
                   'in the corrected one, or retire it: `python .laiath/scripts/subtasks.py set tN cancelled --note "superseded by tM"`.')


_PAYLOAD = None  # the stdin payload of this call, for record_deny


_DENY_STOP = ("A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked; "
              "correct the prompt as NEXT says, or report the blocked work to your parent.")
_ERR_NEXT = ("Every implement dispatch carries one `WP-BRIEF:` line, and headless every subagent dispatch carries one `SUBTASK: tN` line; "
             "correct the one thing line 1 names in this `%s` dispatch (`%s`); dispatch again once, or report the denial to your parent as a hook defect.")
FIRST_MAX_BYTES = 1300
RC9_IDS = {"subtask-line", "no-wp-brief", "multi-brief", "brief-missing", "brief-unregistered", "research-no-brief", "research-multi-brief"}


def _detail_file(rid, text):
    """Playbook R12: store a long detail in `.laiath/.option-pipeline/hook-detail/implement-dispatch-gate-<id>.md` (same path on a
    repeat, overwritten); the project-relative path, or None when the write fails or LAIATH_HOOK_DETAIL_INLINE=1."""
    if os.environ.get("LAIATH_HOOK_DETAIL_INLINE") == "1":
        return None
    try:
        root = os.path.abspath(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
        rel = ".laiath/.option-pipeline/hook-detail/implement-dispatch-gate-%s.md" % re.sub(r"[^\w-]", "-", rid)[:60]
        full = os.path.join(root, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(text.rstrip("\n") + "\n")
        return rel
    except OSError:
        return None


def _call_subject():
    """(owning agent type, first 120 characters of the offending brief path or prompt line) of the denied dispatch call."""
    ti = (_PAYLOAD or {}).get("tool_input") if isinstance(_PAYLOAD, dict) else None
    ti = ti if isinstance(ti, dict) else {}
    agent = re.sub(r"[^\w.-]", "", str(ti.get("subagent_type") or "")) or "unnamed"
    prompt = str(ti.get("prompt") or "")
    m = BRIEF_RE.search(prompt.replace("\\", "/"))
    what = m.group(1) if m else next((ln for ln in prompt.splitlines() if ln.strip()), "(empty prompt)")
    return agent, " ".join(what.replace("`", "'").split())[:120]


def _deny_text(rid, reason, nxt="", detail=""):
    """Hook message contract (SID-009 M1): verdict, NEXT on line 2, STOP, DETAIL; a message over the first-denial budget
    keeps verdict, NEXT and STOP inline and moves the DETAIL block to a detail file (R12; inline when the write fails)."""
    nxt = nxt or _ERR_NEXT % _call_subject()
    det = ((detail.rstrip("\n") + "\n") if detail else "") + LEDGER_REMINDER
    tier = _herr.tier_prefix("RC9") if (_herr is not None and rid in RC9_IDS) else ""

    def _head(what):
        """Line 1 and the overflow of `what`: tiered (RC9 ids) through `_hook_errors.lead_line`, else the old single line."""
        if not tier:
            return "implement-dispatch-gate: denied (%s) \u2014 %s" % (rid, what), None
        return _herr.lead_line("implement-dispatch-gate", "denied", rid, tier, what)

    head, over = _head(reason)
    if over:
        det = over + "\n" + det
    inline = "\n".join([head, "NEXT: " + nxt, "STOP: " + _DENY_STOP, "DETAIL: " + det])
    if len(inline.encode("utf-8")) <= FIRST_MAX_BYTES:
        return inline
    path = _detail_file(rid, det)
    if path is None:
        return inline
    cut = reason if len(reason.encode("utf-8")) <= 200 else reason.encode("utf-8")[:200].decode("utf-8", "ignore").rstrip() + " ..."
    head2, _over2 = _head(cut)
    return "\n".join([head2, "NEXT: " + nxt, "STOP: " + _DENY_STOP, "DETAIL: see " + path])


def _deny(rid: str, reason: str, nxt: str = "", detail: str = "") -> None:
    """Deny the dispatch. `permissionDecisionReason` carries the contract message (`_deny_text`) so Claude has the one correction;
    No user companion line."""
    full = _deny_text(rid, reason, nxt, detail)
    if _herr is not None:
        _herr.record_deny("implement-dispatch-gate", "deny", _PAYLOAD, reason)
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": _herr.repeat_form("implement-dispatch-gate", _PAYLOAD, full),
        },
    }, ensure_ascii=False))
    sys.exit(0)


_yaml_warned = []


def _warned_yaml():
    """True if the warning was already raised in this invocation; marks it raised otherwise."""
    if _yaml_warned:
        return True
    _yaml_warned.append(1)
    return False


def _load_testset(path):
    """Parsed testset dict, or None (missing / unreadable / no yaml): callers fail open.
    A missing file is normal (no record); other failures record a note."""
    if not os.path.isfile(path):
        return None
    try:
        import yaml
        with open(path, encoding="utf-8", errors="replace") as f:
            d = yaml.safe_load(f)
        return d if isinstance(d, dict) else None
    except ImportError:  # PyYAML missing: telemetry note once, bypass (fail open), never parse another way
        if not _warned_yaml():
            _herr.record_note("implement-dispatch-gate", "yaml-missing", "duplicate-command check skipped (PyYAML is not installed)")
        return None
    except Exception as e:
        _note(e)
        return None


def _segments(cmd):
    """Normalized command segments (plan 3.6): split on && || ; | newline, drop `cd x`,
    strip redirections, collapse whitespace."""
    out = []
    for seg in re.split(r"&&|\|\||[;|\n]", cmd or ""):
        seg = re.sub(r"\d*>&\d+", " ", seg)
        seg = re.sub(r"\d*>>?\s*\S+", " ", seg)
        seg = " ".join(seg.split())
        if seg and not re.fullmatch(r"cd\s+\S+", seg):
            out.append(seg)
    return out


def _graph_command(root, graph_path, exp_id):
    """(command, task_dir) of experiment `exp_id` in the graph file, mapped by its .laiath/tasks suffix."""
    i = graph_path.find(".laiath/tasks/")
    if i < 0:
        return None, None
    gp = os.path.join(root, graph_path[i:])
    task_dir = os.path.dirname(gp)
    try:
        with open(gp, encoding="utf-8", errors="replace") as f:
            g = json.load(f)
        for e in g.get("experiments") or []:
            if e.get("id") == exp_id:
                return e.get("command"), task_dir
    except Exception as e:
        _note(e)
    return None, task_dir


def _check_c6b(prompt, root, cur_task_dir):
    """Deny a headless AD-HOC/exp- runner/executor prompt whose command duplicates a testset case command."""
    cands, task_dir = [], None
    for span in re.findall(r"`([^`]+)`", prompt):
        cands.extend(_segments(span))
    for exp_id, gpath in GRAPH_REF_RE.findall(prompt):
        cmd, td = _graph_command(root, gpath, exp_id)
        task_dir = task_dir or td
        if cmd:
            cands.extend(_segments(cmd))
    cands = {c for c in cands if len(c) >= 15}
    if not cands:
        return
    td = task_dir or cur_task_dir
    ts = _load_testset(os.path.join(td, "validation-testset.yaml")) if td else None
    if not ts:
        return
    for c in ts.get("cases") or []:
        cmd = ((c.get("run") or {}).get("cmd")) if isinstance(c, dict) else None
        if isinstance(cmd, str) and cands & set(_segments(cmd)):
            if c.get("new") is True:
                _deny("adhoc-dup-new", "This AD-HOC/exp- runner/executor command duplicates validation case %s (a segment of its run.cmd)."
                      % c.get("id"),
                      "once the last implement WP has reported, run it through the tool so it is recorded: `python "
                      ".laiath/scripts/validation_status.py run %s %s`." % (os.path.basename(td), c.get("id")),
                      "Case %s is `new: true` (it lands with implement): do not run it before implement." % c.get("id"))
            _deny("adhoc-dup", "This AD-HOC/exp- runner/executor command duplicates validation case %s (a segment of its run.cmd)."
                  % c.get("id"),
                  "run it through the tool so it is recorded: `python .laiath/scripts/validation_status.py "
                  "run %s %s`." % (os.path.basename(td), c.get("id")),
                  "Genuinely different experiments (extra env/flag) pass.")


def _wp_items(ledger, task_name=None):
    """(key, item) of implement items whose brief is a plan WP brief (never wp/FIX*.md). With `task_name`
    only briefs under `<task_name>/wp/` count (the headless ledger is shared by every task, RT-10)."""
    out = []
    for k, it in ((ledger or {}).get("items") or {}).items():
        if it.get("owner") != "implement":
            continue
        brief = str(it.get("brief") or "").replace("\\", "/")
        if not WP_BASENAME_RE.match(brief.rsplit("/", 1)[-1]):
            continue
        if task_name and not re.search(r"(?:^|/)%s/wp/[^/]+$" % re.escape(task_name), brief):
            continue
        out.append((k, it))
    return out


def _unfinished_wp_ids(ledger, task_name=None):
    """Ids of pending / in_progress implement items whose brief is a plan WP brief (never wp/FIX*.md)."""
    return [k for k, it in _wp_items(ledger, task_name) if it.get("status") in ("pending", "in_progress")]


def _drop_prep_segments(line):
    """`--tier prep` is the designed pre-tier0 run: drop its command segments, keep the others (RT-07)."""
    if not PREP_TIER_RE.search(line):
        return line
    return " && ".join(s for s in _segments(line) if not PREP_TIER_RE.search(s))


def _wp_list(case):
    w = case.get("wp")
    return [str(x) for x in w] if isinstance(w, list) else ([str(w)] if w else [])


def _check_head_run(prompt, root, cur_task_dir, ledger):
    """Deny a runner/executor prompt that starts HEAD validation while a plan WP implement item is unfinished, or while a
    tier0 case's WP is not registered yet (plan.md K1, C-GATE)."""
    try:
        dirs = _task_dirs(prompt, root)
    except Exception as e:
        _note(e)
        dirs = []
    cands = dirs + ([cur_task_dir] if cur_task_dir else [])
    ts, td = None, (cands[0] if cands else None)
    for d in cands:
        ts = _load_testset(os.path.join(d, "validation-testset.yaml"))
        if ts:
            td = d
            break
    task_name = os.path.basename(os.path.normpath(td)) if td else None
    wp_ids = _unfinished_wp_ids(ledger, task_name)
    cases = [c for c in ((ts or {}).get("cases") or []) if isinstance(c, dict) and c.get("id")]
    registered = {str(it.get("brief") or "").replace("\\", "/").rsplit("/", 1)[-1][:-3]
                  for _, it in _wp_items(ledger, task_name)}
    unreg = []
    for c in cases:
        if c.get("tier") in ("tier0", "smoke") or c.get("smoke") is True:
            unreg.extend(w for w in _wp_list(c) if w not in registered and w not in unreg)
    if not wp_ids and not unreg:
        return
    text = "\n".join(_drop_prep_segments(ln) for ln in prompt.splitlines()
                     if "--at-base" not in ln and not re.search(r"\bprobe\b", ln)
                     and not re.search(r"validation_status\.py\s+ra\b", ln))
    if not re.search(r"\brun\b", text, re.I):
        return
    prep_ids = {str(c.get("id")) for c in cases if c.get("tier") == "prep"}
    ids = [str(c.get("id")) for c in cases if str(c.get("id")) not in prep_ids]
    flags = HEAD_FLAG_RE.search(text)
    cited = [i for i in ids if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(i), text)]
    if not (flags or cited):
        return
    fv = FIX_VERIFY_RE.findall(prompt)
    if fv and not re.search(r"--tier|--remaining", text):
        fv_ids = set(re.findall(r"[\w-]+", " ".join(fv)))
        if all(i in fv_ids for i in cited):
            return  # fix-loop prompt
    prep_cmd = "python .laiath/scripts/validation_status.py run %s --tier prep" % (task_name or "<task>")
    if not wp_ids:
        if not cited:
            return  # only the named-run hole is closed here; sweeps keep their own tier gates
        _deny("head-run-unregistered", "HEAD validation starts after the last implement WP reports; WP(s) %s named by tier0 case(s) have no "
              "implement item registered yet (a later phase), so named HEAD run(s) of %s are denied (an "
              "`AD-HOC-SWEEP:` line does not lift this)." % (", ".join(unreg), ", ".join(cited)),
              "register the later phase's WP items first.",
              "A case that proves an earlier phase before the tier0 sweep is declared `tier: prep` with `wp:`; run "
              "it with `%s` (no `AD-HOC-SWEEP:` line). Or use `FIX-VERIFY: <case ids>`." % prep_cmd)
    _deny("head-run-wp-open", "HEAD validation starts after the last implement WP reports; unfinished plan WP implement item(s): %s."
          % ", ".join(wp_ids),
          "reduce the runner/executor prompt to what it may carry before then (DETAIL), or finish the WP.",
          "Before that, a runner/executor prompt may only carry: "
          "`validation_status.py probe <task>`; `run <task> <id> --at-base` (one line each); `%s` for `tier: prep` "
          "cases; a debug-graph experiment (`exp-<id>` + the `debug-graph*.json` path); or a fix-loop prompt with a "
          "line `FIX-VERIFY: <case ids>`. For an abandoned WP: `python .laiath/scripts/subtasks.py set tN cancelled "
          "--note \"<reason>\"`." % prep_cmd)


def _decide_subtask(agent, prompt, subtasks, root="", cur_task_dir=None):
    if agent == "research":
        n_br = len(set(BRIEF_RE.findall(prompt)))
        if n_br >= 2:
            _deny("research-multi-brief", "One `research` per level-2 card; this dispatch cites more than one brief.",
                  "dispatch one research per brief, each with its own `SUBTASK:` line (parallel is fine).")
        if n_br == 0 and L2_HINT_RE.search(prompt):
            _deny("research-no-brief", "A level-2 card `research` dispatch is missing its `WP-BRIEF: <task>/wp/<WP>.md` line.",
                  "add exactly one `WP-BRIEF: <task>/wp/<WP>.md` line to the prompt and repeat the dispatch.")
    ids = SUBTASK_RE.findall(prompt)
    ledger = None
    try:
        p = subtasks.resolve_subtasks_file()
        if p.is_file():
            ledger = subtasks.load_ledger(p)
    except (subtasks.SubtasksError, ValueError) as e:  # ValueError: corrupt ledger JSON
        _note_ledger(subtasks, e)
        return  # unresolvable/corrupt ledger: `add` would fail too; don't wedge main
    item = None
    if len(ids) == 1 and ledger:
        item = (ledger.get("items") or {}).get(ids[0])
    if agent in ("runner", "executor") and ledger and item is not None and item.get("status") != "cancelled" and (
            "validation_status.py" in prompt and not (GRAPH_EXP_RE.search(prompt) and GRAPH_JSON_RE.search(prompt))):
        _check_head_run(prompt, root, cur_task_dir, ledger)
    if agent in ("runner", "executor") and ledger and TIER_FULL_RE.search(prompt) \
            and not any(it.get("owner") == "check" for it in (ledger.get("items") or {}).values()):
        _deny("sweep-before-check", "tier1/tier2 sweep dispatched before any `check` review.",
              "dispatch `check` with `CHECK-MODE: review <sha>` in parallel (register: `python "
              ".laiath/scripts/subtasks.py add --title \"check review\" --owner check --kind check`), "
              "then run the tier1/tier2 sweep.")
    if item is not None and item.get("status") != "cancelled":
        graph_ok = GRAPH_EXP_RE.search(prompt) and GRAPH_JSON_RE.search(prompt)
        if agent in ("runner", "executor") and "validation_status.py" not in prompt and not ADHOC_RE.search(prompt) \
                and not graph_ok:
            _deny("runner-no-tool", "Headless runner/executor validation must go through the tool: no `validation_status.py` "
                  "reference in the prompt.",
                  "put `python .laiath/scripts/validation_status.py impact <task> --target <ids>` then `run <task> <id>` per case "
                  "in the prompt.",
                  "For a genuinely ad-hoc command add a line `AD-HOC-SWEEP: <reason>` (reason >= 15 chars). An "
                  "`exp-<id>` reference must come with the `debug-graph*.json` path.")
        if agent in ("runner", "executor") and "validation_status.py" not in prompt:
            _check_c6b(prompt, root, cur_task_dir)
        return
    if len(ids) >= 2:
        why = "cites %d SUBTASK lines; cite exactly one." % len(ids)
    elif not ids:
        why = "has no `SUBTASK: t<N>` line."
    else:
        why = "%s is not a registered, non-cancelled subtask." % ids[0]
    _deny("subtask-line", "Headless %s dispatch %s" % (agent, why),
          "register, then add the line `SUBTASK: t<N>` to the prompt: "
          "python .laiath/scripts/subtasks.py add --title \"<short title>\" --owner %s --kind %s"
          % (agent, subtasks.default_kind(agent)),
          DOC_PATH_RULE if agent == "research" or is_plan_type(agent) else "")


def _section(text, head_re):
    m = head_re.search(text)
    if not m:
        return None
    rest = text[m.end():]
    n = H2_RE.search(rest)
    return rest[:n.start()] if n else rest


EST_CELL_RE = re.compile(r"^\s*~?\s*(\d+(?:\.\d+)?)\s*(?:min)?\s*$")  # `6`, `6.5`, `~6`, `6 min`
LONG_ROW_MIN = 4.0  # expected minutes: the executor-vs-runner threshold
DEFERRED_MAIN_RE = re.compile(r"deferred:\s*main", re.I)


def _check_stage_long_rows(b, text):
    """Deny a Build+ULT stage brief with an undeferred ULT row of LONG_ROW_MIN minutes or more."""
    if not STAGE_BRIEF_RE.match(os.path.basename(b)):
        return
    ult = _section(text, ULT_HEAD_RE)
    if ult is None:
        return
    bad = []
    for r in [m.group(0) for m in ULT_ROW_RE.finditer(ult)]:
        cells = _split_table_cells(r.rstrip().rstrip("|"))
        uid = re.match(r"\|\s*(U\d+)", r).group(1)
        em = EST_CELL_RE.match(cells[4]) if len(cells) >= 6 else None  # cells[0] is empty: | id | req | design | est | cmd |
        if not em or float(em.group(1)) < LONG_ROW_MIN or DEFERRED_MAIN_RE.search(r):
            continue
        bad.append(uid)
    if bad:
        _deny("stage-long-row", "Stage brief %s has ULT row(s) %s expected at %g minutes or more and not marked `deferred: main`."
              % (b, " ".join(bad), LONG_ROW_MIN),
              "split each such row (a build or suite row too) into its own `executor` item that main registers and dispatches, and mark the row "
              "`deferred: main` in the brief (rule: docs/harness/executor-vs-runner.md section 12); then repeat the dispatch.")


FILES_ITEM_RE = re.compile(r"^\s*(?:[-*]|\d+\.)\s+[^`\n]*`([^`\n]*)`", re.M)


def _files_paths(text):
    """Paths of the `## Files` section: only the FIRST backticked token of each list-item line counts
    (prose lines and later backtick spans are ignored)."""
    out = []
    for tok in FILES_ITEM_RE.findall(_section(text, FILES_HEAD_RE) or ""):
        if re.fullmatch(r"[\w./-]+\.\w+", tok):
            out.append(tok)
    return out


def _level2_problem(b, text):
    """Return (CLASS, neutral, recovery) for an unfilled / undecided level-2 card on a qualifying
    brief, else None. `neutral` states the problem, `recovery` the next steps."""
    facts = _section(text, FACTS_RE)
    if facts is None:
        return None  # legacy brief
    m = EST_RE.search(text)
    est = int(m.group(1)) if m else 0
    files = set(_files_paths(text))
    if not (est >= 30 or len(files) > 2):
        return None
    if SKIP_RE.search(facts):
        return None
    body = re.sub(r"_\(.*?\)_", "", facts, flags=re.S)
    if not [ln for ln in body.splitlines() if ln.strip() and not ln.lstrip().startswith("LEVEL2-SKIP:")]:
        why = "est_calls %d >= 30" % est if est >= 30 else "%d files > 2" % len(files)
        stem = os.path.splitext(os.path.basename(b))[0]
        return ("UNFILLED",
              "Brief %s qualifies for level 2 (%s) but `## Facts (level 2)` is unfilled." % (b, why),
              "Next: (1) register + dispatch `research` with `model: \"sonnet\"` and prompt lines `WP-BRIEF: %s` and "
              "`SUBTASK: t<N>` (register: `python .laiath/scripts/subtasks.py add --title \"L2 facts %s\" "
              "--owner research --kind research`); (2) after all cards: ONE `plan` spawn for the "
              "level-2 decision. Or, if level 2 is "
              "genuinely unnecessary, have plan write `LEVEL2-SKIP: <reason>` in the Facts section. "
              "A Facts line counts unfilled only as the placeholder `_( ... )_`; a plain `( ... )` line counts as filled."
              % (b, stem))
    if not os.path.basename(b).startswith("FIX") and not REEST_FINAL_RE.search(text):
        return ("NO-DECISION",
              "Brief %s has filled level-2 facts but no `Re-estimate (final): <n>` line: the level-2 decision "
              "has not been taken." % b,
              "Run the level-2 decision `plan` spawn before dispatching implement.")
    re_all = REEST_FINAL_RE.findall(text) or REEST_RE.findall(text)  # (final) wins, else last plain
    if re_all and int(re_all[-1]) > 50 and not SPLIT_RE.search(text):
        return ("REEST>50",
              "Brief %s re-estimate %s > 50; the level-2 decision has not been taken." % (b, re_all[-1]),
              "plan must split it into WP<n>a/WP<n>b and write a `SPLIT -> WP<n>a, WP<n>b` line in the brief, or record an "
              "overriding `Re-estimate (final): <n>` with n <= 50 and its decision (a final estimate above 50 is "
              "denied the same way) before implement is dispatched.")


def _check_level2(b, text):
    """Deny an unfilled / undecided level-2 card on a qualifying brief (plan.md section 2)."""
    pr = _level2_problem(b, text)
    if pr:
        rec = re.sub(r"^Next:\s*", "", pr[2])
        _deny("level2-" + pr[0].lower(), pr[1], rec)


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


TESTROW_PATH_RE = re.compile(r"((?:\.claude/hooks/tests|\.laiath/scripts/tests)/(?:[\w.-]+/)*_?test_\w+\.py)")
TESTROW_HOOK_RE = re.compile(r"--hook[ =]([^\s`]+)")
TESTROW_SELECT_RE = re.compile(r"--(?:hook|file|since|changed|pytest|ignore|list)\b")
HOOK_TESTS = ".claude/hooks/tests/"


def _manifest_covers():
    """MANIFEST of run_tests.py read via ast; None on any failure (fail open)."""
    try:
        import ast
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "run_tests.py")
        with open(src, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MANIFEST" for t in node.targets):
                return ast.literal_eval(node.value)
    except Exception:
        return None
    return None


def _testrow_uncovered(files_text, ult_body):
    """Test files named in ## Files that no `## ULT` row command runs (rule: a test file in `## Files` needs a `## ULT` row that runs it)."""
    tests = []
    for p in TESTROW_PATH_RE.findall(files_text):
        if p not in tests:
            tests.append(p)
    if not tests:
        return []
    rows = "\n".join(m.group(0) for m in ULT_ROW_RE.finditer(ult_body))
    cmds = " ".join(re.findall(r"`[^`\n]+`", rows))
    hooks = TESTROW_HOOK_RE.findall(cmds)
    man = None
    out = []
    for p in tests:
        base = os.path.basename(p)
        if base in cmds:
            continue
        if p.startswith(HOOK_TESTS):
            rel = p[len(HOOK_TESTS):]
            if "run_tests.py" in cmds and (not TESTROW_SELECT_RE.search(cmds) or "--changed" in cmds):
                continue
            if "--file" in cmds and rel in cmds:
                continue
            if hooks:
                if man is None:
                    man = _manifest_covers() or {}
                ent = man.get(rel)
                if not ent:
                    continue  # new file or unreadable MANIFEST: fail open
                cov = {os.path.basename(c) for c in ent.get("covers", ())}
                if any(h in cov for h in hooks):
                    continue
        elif "pytest" in cmds and ".laiath/scripts/tests" in cmds:
            continue
        out.append(base)
    return out


HARNESSROW_PATH_RE = re.compile(r"(?<![\w./-])((?:\.claude/hooks|\.claude/agents|docs/harness)/[\w./-]+|CLAUDE\.md|AGENTS\.md)")


def _harnessrow_missing(files_text, ult_body):
    """Harness-root paths in ## Files when no `## ULT` row runs `run_tests.py --changed` or a full run."""
    paths = []
    for p in HARNESSROW_PATH_RE.findall(files_text):
        if not p.startswith(HOOK_TESTS) and p not in paths:
            paths.append(p)
    if not paths:
        return []
    rows = "\n".join(m.group(0) for m in ULT_ROW_RE.finditer(ult_body))
    cmds = " ".join(re.findall(r"`[^`\n]+`", rows))
    if "run_tests.py" in cmds and (not TESTROW_SELECT_RE.search(cmds) or "--changed" in cmds):
        return []
    return paths


def _ledger_decision_ids(root):
    """Set of decision ids in `<root>/.laiath/.option-pipeline/ledger.jsonl`; None when the ledger is missing or unreadable."""
    path = os.path.join(root, ".laiath", ".option-pipeline", "ledger.jsonl")
    if not os.path.isfile(path):
        return None
    ids = set()
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    did = json.loads(line)["decision"]["id"]
                except (ValueError, KeyError, TypeError):
                    continue
                if isinstance(did, str):
                    ids.add(did)
    except OSError:
        return None
    return ids


def _check_plan_cli(task_dir):
    """Warnings for `<task_dir>/plan.md`: size over PLAN_MAX_BYTES, and every `d-<slug>` id named in it that the decision ledger lacks."""
    plan = os.path.join(task_dir, "plan.md")
    if not os.path.isfile(plan):
        return
    try:
        size = os.path.getsize(plan)
        with open(plan, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return
    if size > PLAN_MAX_BYTES:
        print("BRIEF-WARN %s PLAN-SIZE plan.md is %d bytes > %d (card target ~25 KB): split it, move detail to wp/ briefs or a docs/harness "
              "article, so plan.md stays readable for check and red-team." % (plan, size, PLAN_MAX_BYTES))
    ledger = _ledger_decision_ids(os.path.abspath(os.path.join(task_dir, "..", "..", "..")))
    if ledger is None:
        return
    missing = sorted({m.group(0) for m in PLAN_DID_RE.finditer(text)} - ledger)
    if missing:
        print("BRIEF-WARN %s PLAN-DID-UNRESOLVED %d d- id(s) named in plan.md are not in the decision ledger: %s%s "
              "(record each with `python .laiath/scripts/decide.py record --id <d-id> ...`, or fix the id)."
              % (plan, len(missing), " ".join(missing[:10]), " ..." if len(missing) > 10 else ""))


def _check_briefs_cli(task_dir):
    """`--check-briefs <task_dir>`: report level-2 / estimate problems across all wp/*.md briefs."""
    task_dir = os.path.abspath(task_dir)
    wp_dir = os.path.join(task_dir, "wp")
    if not os.path.isdir(task_dir):
        print("BRIEF-CHECK error: task_dir is not a directory: %s" % task_dir)
        sys.exit(2)
    if not os.path.isdir(wp_dir):
        print("BRIEF-CHECK error: wp directory not found: %s" % wp_dir)
        sys.exit(2)
    paths = sorted(glob.glob(os.path.join(wp_dir, "*.md")))
    if not paths:
        print("BRIEF-CHECK error: no *.md briefs found in %s" % wp_dir)
        sys.exit(2)
    k = 0
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if SPLIT_RE.search(text):
            continue
        bn = os.path.basename(p)
        probs = []
        if (WP_BASENAME_RE.match(bn) and _section(text, FACTS_RE) is not None) or re.match(r"^FIX[\w.+-]*\.md$", bn):
            hm = ULT_HEAD_RE.search(text)
            rows = []
            body = ""
            if hm:
                body = text[hm.end():]
                n = H2_RE.search(body)
                body = body[:n.start()] if n else body
                rows = [m.group(0) for m in ULT_ROW_RE.finditer(body)]
            if not rows and not re.search(r"^\s*none:\s*\S", body, re.M):
                print("BRIEF-WARN %s ULT-MISSING brief has no `## ULT` table row and no `none: <reason>` line" % p)
            if hm:
                try:
                    miss = _testrow_uncovered(_section(text, FILES_HEAD_RE) or "", body)
                except Exception:
                    miss = []
                if miss:
                    probs.append(("ULT-TESTROW",
                                  "%s listed in ## Files but no ## ULT row runs it: add "
                                  "`| U<n> | <req> | <design> | <est_min> | `python3 .claude/hooks/tests/run_tests.py --file <manifest key>` |` "
                                  "(plan card: a brief that adds or edits a test file lists its run command as a ## ULT row)."
                                  % " ".join(miss), ""))
            if hm:
                try:
                    hmiss = _harnessrow_missing(_section(text, FILES_HEAD_RE) or "", body)
                except Exception:
                    hmiss = []
                if hmiss:
                    print("BRIEF-WARN %s ULT-HARNESSROW %s listed in ## Files but no ## ULT row runs `run_tests.py --changed`: add "
                          "`python3 .claude/hooks/tests/run_tests.py --changed` and "
                          "`python3 .claude/hooks/tests/run_tests.py --file meta/test_runner_manifest.py` as rows "
                          "(plan card: a brief editing a hook, agent card, CLAUDE.md, AGENTS.md or docs/harness lists both)."
                          % (p, " ".join(hmiss[:3])))
            if rows:
                nocmd = [re.match(r"\|\s*(U\d+)", r).group(1) for r in rows
                         if not re.search(r"`[^`]+`", _split_table_cells(r.rstrip().rstrip("|"))[-1])]
                if nocmd:
                    print("BRIEF-WARN %s ULT-NOCMD %s command cell has no backticked span" % (p, " ".join(nocmd)))
                is_build = STAGE_BRIEF_RE.match(bn) is not None
                long_ids, noest, total = [], [], 0.0
                for r in rows:
                    cells = _split_table_cells(r.rstrip().rstrip("|"))
                    uid = re.match(r"\|\s*(U\d+)", r).group(1)
                    em = EST_CELL_RE.match(cells[-2]) if len(cells) >= 5 else None
                    if not em:
                        noest.append(uid)
                        continue
                    if is_build and uid == "U1":
                        continue
                    est = float(em.group(1))
                    total += est
                    if est > 2:
                        long_ids.append(uid)
                if noest:
                    print("BRIEF-WARN %s ULT-NOEST %s est_min is not a number "
                          "(| U<n> | requirement | design | est_min | command |)" % (p, " ".join(noest)))
                if long_ids:
                    print("BRIEF-WARN %s ULT-LONG %s est_min > 2 (ULT rows: none > 2 min)" % (p, " ".join(long_ids)))
                if total > 5:
                    print("BRIEF-WARN %s ULT-TOTAL %g selected ULT rows total > 5 min "
                          "(a stage brief's U1 is not in this total; a U1 of %g minutes or more is checked by stage-long-row)"
                          % (p, total, LONG_ROW_MIN))
        pr = _level2_problem(p, text)
        if pr:
            probs.append(pr)
        m = EST_RE.search(text)
        if m and int(m.group(1)) > 50 and not REEST_RE.search(text):
            probs.append(("EST>50", "est_calls %s > 50 and no Re-estimate line" % m.group(1), ""))
        for cls, neutral, recovery in probs:
            print("BRIEF-CHECK %s %s %s" % (p, cls, " ".join((neutral + " " + recovery).split())))
            k += 1
    _check_plan_cli(task_dir)
    print("BRIEF-CHECK briefs=%d problems=%d" % (len(paths), k))
    sys.exit(1 if k else 0)


def _redteam_open_plan_ids(tdir, err=None):
    """Open plan-side ids (`validation_status.py redteam --verify --only plan`): [(id, state, what)] with state `plan` or
    `unrun` (an RA row whose check has no record); `what` is the RA-FORM text. None if the tool fails; `err` (a list)
    then receives the cause (`timeout`, `rc <n>` or `error <name>`)."""
    try:
        r = subprocess.run(
            [sys.executable, os.path.join(HERE_ROOT, ".laiath", "scripts", "validation_status.py"),
             "redteam", tdir, "--verify", "--only", "plan"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8)
    except (OSError, subprocess.SubprocessError) as e:
        _note(e)
        if err is not None:
            err.append("timeout" if isinstance(e, subprocess.TimeoutExpired) else "error " + type(e).__name__)
        return None
    if r.returncode not in (0, 3):
        _note(RuntimeError("redteam --verify rc=%d: %s" % (r.returncode, (r.stderr or "")[-300:])))
        if err is not None:
            err.append("rc %d" % r.returncode)
        return None
    return [(m.group(1), m.group(2), m.group(3) or "") for m in RT_OPEN_RE.finditer(r.stdout)]


def _ra_declared(tdir):
    """True when plan.md has a `## Runtime assumptions` heading with a yaml block, or ra-results.json exists."""
    if os.path.isfile(os.path.join(tdir, "ra-results.json")):
        return True
    try:
        with open(os.path.join(tdir, "plan.md"), encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return False
    m = RA_HEADING_RE.search(text)
    if not m:
        return False
    rest = text[m.end():]
    nxt = H2_RE.search(rest)
    return bool(RA_FENCE_RE.search(rest[:nxt.start()] if nxt else rest))


def _check_open_ids(task, tdir, ra, ra_only):
    """Deny while plan-side ids are open: RA rows never run (`unrun`), RA rows failed / inconclusive with no disposition,
    a malformed RA block (`RA-FORM`), and unless `ra_only` the red-team ids. A verify that cannot finish denies only with
    an RA block (`ra`); without one the old "a tool error allows" rule stands."""
    err = []
    open_ids = _redteam_open_plan_ids(tdir, err)
    if open_ids is None:
        if ra:
            _deny("ra-unverified", "Task %s: the plan's runtime assumptions could not be verified (redteam --verify: %s)."
                  % (task, err[0] if err else "failed"),
                  "run `python .laiath/scripts/validation_status.py redteam .laiath/tasks/%s --verify --only plan` "
                  "by hand and clear its RT-OPEN lines before implement." % task)
        return
    form = [w for i, s, w in open_ids if i == "RA-FORM"]
    unrun = [i for i, s, w in open_ids if s == "unrun" and i != "RA-FORM"]
    ra_plan = [i for i, s, w in open_ids if s == "plan" and i.startswith("RA-") and i != "RA-FORM"]
    rt = [] if ra_only else [i for i, s, w in open_ids if s == "plan" and not i.startswith("RA-")]
    reasons, hints = [], []
    if rt:
        reasons.append("Task %s: red-team ids not dispositioned in plan.md `Red-team disposition`: %s."
                       % (task, ", ".join(rt)))
        hints.append("Spawn `plan` for L2-RT before implement; it finishes with `python .laiath/scripts/validation_status.py "
                     "redteam .laiath/tasks/%s --verify --only plan` exit 0. A `scope` id needs `in scope -> WP<n> / <case>` or "
                     "`rejected: <file:line> \"<input quote>\"`." % task)
    if form:
        reasons.append("Task %s: plan.md `## Runtime assumptions` is malformed (RA-FORM %s)." % (task, "; ".join(form)))
        hints.append("Fix the plan.md `## Runtime assumptions` block (RA-FORM lines of `validation_status.py redteam "
                     ".laiath/tasks/%s --verify --only plan`)." % task)
    if unrun:
        reasons.append("Task %s: runtime-assumption checks never ran: %s (RT-OPEN <id> unrun)." % (task, ", ".join(unrun)))
        hints.append("Dispatch `executor` (a run at or above the executor threshold, see docs/harness/waiting-time-playbook.md) or `runner` for `python .laiath/scripts/validation_status.py ra .laiath/tasks/%s` before "
                     "implement (its own runner/executor dispatch)." % task)
    if ra_plan:
        reasons.append("Task %s: runtime assumptions failed or inconclusive with no plan disposition in `Red-team "
                       "disposition`: %s (RT-OPEN <id> plan)." % (task, ", ".join(ra_plan)))
        hints.append("Spawn `plan` for L2-RT: each `RA-<n> | revise -> <WP|section x>: <what>`, `blocked -> V<nn>` or "
                     "`user gap: <reason>` row, then `validation_status.py redteam .laiath/tasks/%s --verify --only plan` "
                     "exit 0." % task)
    if reasons:
        _deny("plan-ids-open", " ".join(reasons), hints[0], "\n".join(hints[1:]))


LITE_CHECK_RE = re.compile(
    r"^LITE-CHECK: wps=(\d+) files=(\d+) kernel=(yes|no) contract=(yes|no) perf=(yes|no) -> (lite(?: \(user-forced\))?|upgrade)$", re.M)
LITE_CHECK_FORMAT = "LITE-CHECK: wps=<n> files=<n> kernel=yes|no contract=yes|no perf=yes|no -> lite|upgrade [(user-forced), only after lite]"


def _check_lite(b, root):
    """Lite mode (plan-lite card): an implement dispatch of a `feature-lite` task needs a consistent plan-lite.md, a
    brief count equal to its `wps`, no RA block and an FL testset; `-> lite (user-forced)` skips only the over-limit deny. FIX briefs and other task types pass untouched.
    HOOK-CHANGE-TRIAGE hook-message-contract: new deny `lite-check`; failure was "a lite plan could grow past the lite limits unnoticed"; verdict: HOOK-WRONG; evidence: no gate read plan-lite.md before implement; NEXT names plan re-spawn or set-type feature-enable.
    HOOK-CHANGE-TRIAGE hook-message-contract: lite-check fix texts name `plan-lite` instead of `plan` with PLAN-MODE: lite; verdict: HOOK-WRONG: lite planning moved to its own agent type; NEXT names the new type.
    HOOK-CHANGE-TRIAGE hook-message-contract: kernel=yes trigger removed (user 2026-12-03); verdict: HOOK-WRONG: lite could not carry a kernel change; NEXT unchanged."""
    m = TASK_RE.search(b)
    if not m:
        return
    if re.match(r"^FIX", b.replace("\\", "/").rsplit("/", 1)[-1], re.I):
        return
    tdir = os.path.join(root, ".laiath", "tasks", m.group(1))
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import task_types
    if task_types.task_type(tdir) != "feature-lite":
        return
    rel = ".laiath/tasks/%s" % m.group(1)
    fix = ("fix plan-lite: re-spawn `plan-lite` for %s, then dispatch implement again." % rel)
    if os.path.exists(os.path.join(tdir, "plan.md")):
        _deny("lite-check", "a feature-lite task has plan-lite.md only (plan.md exists).", fix)
    try:
        with open(os.path.join(tdir, "plan-lite.md"), encoding="utf-8", errors="replace") as f:
            plan = f.read()
    except OSError:
        plan = None
    lines = LITE_CHECK_RE.findall(plan) if plan is not None else []
    if len(lines) != 1:
        _deny("lite-check", "plan-lite.md is missing or does not carry exactly one `LITE-CHECK:` line. "
              "Format (one line, exact): %s" % LITE_CHECK_FORMAT, fix + " Write the line exactly as: " + LITE_CHECK_FORMAT)
    wps, files, kernel, contract, perf, verdict = lines[0]
    wps, files = int(wps), int(files)
    over = wps > 2 or files > 8 or "yes" in (contract, perf)
    if verdict == "upgrade" or (over and verdict == "lite"):
        _deny("lite-check", "the LITE-CHECK line says upgrade or exceeds the lite limits (wps=%d files=%d kernel=%s "
              "contract=%s perf=%s)." % (wps, files, kernel, contract, perf),
              "python .laiath/scripts/task.py set-type %s feature-enable, then dispatch `scope`." % rel,
              "lite limits: wps <= 2, files <= 8, contract=perf=no (kernel=yes is allowed: its WP goes to kernel-design-impl). "
              "If prd.md quotes the user asking for lite, re-spawn `plan-lite` to write `-> lite (user-forced)` instead.")
    briefs = [p for p in glob.glob(os.path.join(tdir, "wp", "WP*.md"))
              if not os.path.basename(p).startswith("WP-BUILD-ULT")]
    if wps != len(briefs):
        _deny("lite-check", "LITE-CHECK wps=%d but wp/ holds %d WP brief(s). Format (one line, exact): %s"
              % (wps, len(briefs), LITE_CHECK_FORMAT), fix + " Write the line exactly as: " + LITE_CHECK_FORMAT)
    if RA_HEADING_RE.search(plan):
        _deny("lite-check", "plan-lite.md carries a `## Runtime assumptions` heading.", fix)
    ts = _load_testset(os.path.join(tdir, "validation-testset.yaml"))
    if task_types.lite_kind((ts or {}).get("task_type")) != "FL":
        _deny("lite-check", "the testset task_type is not [FL].", fix)


def _check_redteam(b, root, ledger):
    """M1: FE/ME/BF/PO task needs a red-team testset artifact (or a recorded fallback) and, before the first implement
    completes, every plan-owned RT id dispositioned. Any task type with a plan.md RA block (or ra-results.json) also needs
    every runtime-assumption check run and dispositioned before the first implement completes.
    Returns an additionalContext string for the fallback allow, else None."""
    m = TASK_RE.search(b)
    if not m:
        return None
    tdir = os.path.join(root, ".laiath", "tasks", m.group(1))
    tpath = os.path.join(tdir, "validation-testset.yaml")
    ra = _ra_declared(tdir)
    ts = _load_testset(tpath)
    if ts is not None:
        tt = ts.get("task_type")
        types = set(tt) if isinstance(tt, list) else {tt}
        types = {str(t).strip() for t in types}
    else:
        mm = None
        try:
            with open(tpath, encoding="utf-8", errors="replace") as f:
                mm = TASK_TYPE_RE.search(f.read())
        except FileNotFoundError:
            if not ra:
                return None
        except OSError as e:
            _note(e)
            if not ra:
                return None
        types = set(re.findall(r"[A-Z]{2}", mm.group(1))) if mm else set()
    m1 = bool(types & M1_TYPES)
    if not (m1 or ra):
        return None
    items = ((ledger or {}).get("items") or {}).values()
    implement_done = any(it.get("owner") == "implement" and it.get("status") == "completed" for it in items)
    if not m1:
        if not implement_done:
            _check_open_ids(m.group(1), tdir, ra, True)
        return None
    try:
        with open(os.path.join(tdir, "testset-redteam.md"), encoding="utf-8", errors="replace") as f:
            rt = f.read()
    except OSError:
        rt = ""
    if REDTEAM_OK_RE.search(rt) and not REDTEAM_FAILED_RE.search(rt):
        if implement_done:
            return None  # past the first implement: dispositions were due earlier
        _check_open_ids(m.group(1), tdir, ra, False)
        return None
    ctx = "REDTEAM-MISSING: check review mode owns the section 5b coverage review of the testset"
    fallback = bool(REDTEAM_FAILED_RE.search(rt)) or any(
        it.get("owner") == "red-team" and it.get("status") in ("completed", "cancelled") for it in items)
    if fallback:
        if ra and not implement_done:
            _check_open_ids(m.group(1), tdir, ra, True)
        return ctx
    _deny("redteam-missing", "Task %s is %s, but the red-team testset review (%s/testset-redteam.md) is missing or not OK."
          % (m.group(1), "/".join(sorted(types & M1_TYPES)), ".laiath/tasks/" + m.group(1)),
          "dispatch `red-team` in testset mode (validation-testset skill section 5b) before implement.",
          "It writes %s/testset-redteam.md (lines `DEMAND ...` / `OK ...`). If red-team crashed or "
          "returned nothing: add a line `REDTEAM-FAILED <reason >= 15 chars>` to that file, or register the "
          "red-team subtask and mark it completed/cancelled; check review then covers section 5b."
          % (".laiath/tasks/" + m.group(1)))


_ROUTE_TEXT = {
    "route-closed": "the escalate is closed (no review/gate escalate record to route from)",
    "escalate-open": "the newest escalate has no plan resolution yet",
}


def _check_fix_route(t, tdir, b, root, cv, subtasks):
    """An unlisted FIX brief is dispatchable only via plan's resolution record (cv.route_brief, content hash)."""
    hint = ("The check agent records its not_clear verdict with this brief first; after an escalate, "
            "plan records it with check_verdict.py resolve (fix: wp/FIX<n>.md). A wp/FIX<n>.md name is "
            "reserved for check-written briefs: a fix brief plan originates uses a wp/WP-<id>.md name with "
            "covers_wp amended"
            "\n%s" % cv.RECORD_HINT)
    nxt = ("have the `check` agent list this brief in a not_clear verdict record (after an escalate, `plan` records it with check_verdict.py resolve); "
           "for a brief that is not a check-written fix, use a `WP-<id>` brief name.")
    nl = ("FIX brief %s is not listed in any check verdict record's `fix`; after an escalate, plan records it "
          "with check_verdict.py resolve." % b)
    try:
        with open(os.path.join(root, b), "rb") as f:
            raw = f.read()
    except OSError:
        _deny("fix-brief-unreadable", "FIX brief %s cannot be read." % b, nxt, hint)
    ok, reason = cv.route_brief(tdir, b, raw)
    if not ok:
        if reason == "not-listed":
            _deny("fix-brief-not-listed", nl, nxt, hint)
        if reason == "hash-mismatch":
            _deny("fix-brief-changed", "FIX brief %s changed after plan resolved the escalate; check lists the new version." % b,
                  "have the `check` agent record a not_clear verdict listing the edited brief (a resolution is final: `resolve` is refused a second time).", hint)
        _deny("fix-route-refused", "FIX brief %s is not listed in a check verdict record's `fix` and the plan route is refused: %s (%s)."
              % (b, reason, _ROUTE_TEXT.get(reason, reason)), nxt + " A Build+ULT stage failure is not a fix route: it goes to `debug` (`NOT-MINE -> debug`).", hint)
    text = raw.decode("utf-8", errors="replace")
    if not cv.brief_ult_ok(text):
        _deny("fix-brief-no-ult", "FIX brief %s has no ## ULT row and no none: line." % b,
              "add a `## ULT` table row `| U<n> | ... |` or a `none: <reason>` line to the brief.")


def _check_escalate(agent, prompt, briefs, root, cv, subtasks):
    """Tasks with check-verdicts.jsonl: an unresolved newest `escalate` blocks implement and
    FIX-citing debug dispatches; a FIX brief must be listed in some record's `fix`."""
    if agent not in ("implement", "debug"):
        return
    tasks = {m.group(1) for b in briefs for m in [TASK_RE.search(b)] if m}
    if not tasks:
        tasks = set(TASK_RE.findall(prompt))
    for t in sorted(tasks):
        tdir = os.path.join(root, ".laiath", "tasks", t)
        if not os.path.isfile(os.path.join(tdir, cv.FILE)):
            continue
        recs = cv.load(tdir)
        if agent == "debug" and ".laiath/tasks/%s/wp/FIX" % t not in prompt and "%s/wp/FIX" % t not in prompt:
            pass
        else:
            oe = cv.open_escalate(tdir)
            if oe is not None:
                ts = str(oe.get("ts", ""))
                _deny("escalate-open", "Task %s: the newest check verdict is `escalate` (%s) and it is not resolved: no plan "
                      "resolution record in %s/escalations.jsonl, or (interactive run only) the plan limit is reached "
                      "for this loop and no user-answer record is recorded for it." % (t, str(oe.get("reason", ""))[:100],
                                                         ".laiath/tasks/" + t),
                      "spawn `plan` to resolve it (check_verdict.py resolve --escalate-ts %s); no implement or "
                      "FIX-citing debug dispatch until then." % ts,
                      "RECORD_HINT of .laiath/scripts/check_verdict.py holds the interactive and headless rule:\n%s"
                      % cv.RECORD_HINT)
        if agent == "implement" and len(briefs) == 1 and TASK_RE.search(briefs[0]):
            b = briefs[0]
            if re.match(r"^FIX[\w.+-]*\.md$", b.rsplit("/", 1)[-1], re.I) and TASK_RE.search(b).group(1) == t:
                if not any(b == f for r in recs for f in (r.get("fix") or [])):
                    _check_fix_route(t, tdir, b, root, cv, subtasks)


def _scope_check_dir(tdir, root, headless, scope_validate):
    """Deny unless `tdir` has plan.md or a valid scope.json (plan.md D8 C-MAND, D7 C-DENY)."""
    if os.path.isfile(os.path.join(tdir, "plan.md")):
        return
    name = os.path.basename(tdir.rstrip("/\\"))
    rel = ".laiath/tasks/" + name
    findings = scope_validate.validate(tdir, gate=True, headless=headless)
    if not findings:
        return
    src = rel + "/prd.md" if os.path.isfile(os.path.join(tdir, "prd.md")) else rel + "/scope/request.md"
    reg = ""
    if headless:
        reg = ("Headless: register first `python .laiath/scripts/subtasks.py add --title \"scope %s\" "
               "--owner scope`, then put the line `SUBTASK: t<N>` in the scope prompt.\n" % name)
    _deny("plan-no-scope", "plan L1 blocked: %s has no valid scope (every task needs scope before plan)." % rel,
          "dispatch the `scope` agent (`subagent_type: scope`) with the prompt naming the source "
          "document `%s` and the output `%s/scope/scope.json`." % (src, rel),
          "%sThen `python .laiath/scripts/scope_validate.py %s --gate%s` must exit 0, then re-dispatch `plan`.\nFindings:\n  %s"
          % (reg, rel, " --headless" if headless else "", "\n  ".join("%s: %s" % f for f in findings[:12])))


def _task_dirs(prompt, root):
    """Task dirs a dispatch targets: prompt-named dirs holding task.json, else [current task], else []."""
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    from pathlib import Path
    import os as _os, sys as _sys
    _d = _os.path.dirname(_os.path.abspath(__file__))
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    import _task_pointer as _tp
    named = []
    for n in TASK_PATH_RE.findall(prompt):
        d = os.path.join(root, ".laiath", "tasks", n)
        if os.path.isfile(os.path.join(d, "task.json")) and d not in named:
            named.append(d)
    if named:
        return named
    cur = _tp.current_task_path(root)
    return [str(cur)] if cur is not None else []


DOD_SINCE_TS = "2026-12-23T00:00:00Z"


def _check_dod(prompt, root, agent):
    """A new `general` task (createdTs >= DOD_SINCE_TS) needs a prd `## Definition of done` before a plan or implement dispatch.
    Unreadable files fail open (the caller notes any error)."""
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import task_types
    from dod import dod_ok  # shared helper; the hook imports it, not task_cmds
    for d in _task_dirs(prompt, root):
        if task_types.task_type(d) != "general":
            continue
        try:
            with open(os.path.join(d, "task.json"), encoding="utf-8") as f:
                created = (json.load(f) or {}).get("createdTs") or ""
        except (OSError, ValueError):
            continue
        if not isinstance(created, str) or created < DOD_SINCE_TS:
            continue
        try:
            with open(os.path.join(d, "prd.md"), encoding="utf-8") as f:
                prd = f.read()
        except (OSError, UnicodeDecodeError):
            continue
        if not dod_ok(prd):
            t = os.path.basename(d.rstrip("/\\"))
            _deny("dod-missing", "%s blocked: prd.md of .laiath/tasks/%s has no `## Definition of done` with content." % (agent, t),
                  "write it (what is done, which files and docs must agree, how it is verified), then re-dispatch.")


def _plan_target_dirs(prompt, root):
    """_task_dirs for a plan L1 check: when the prompt names several task dirs and one is the current task, only the
    current task is the plan target; the others are reference input (HG-001)."""
    dirs = _task_dirs(prompt, root)
    if len(dirs) > 1:
        from pathlib import Path
        from common.paths import get_current_task_abs
        cur = get_current_task_abs(Path(root))
        if cur is not None:
            key = os.path.normcase(os.path.abspath(str(cur)))
            for d in dirs:
                if os.path.normcase(os.path.abspath(d)) == key:
                    return [d]
    elif len(dirs) == 1:
        # one named dir that is a completed task other than the bound current task is reference input, not this dispatch's own task
        from pathlib import Path
        from common.paths import get_current_task_abs
        cur = get_current_task_abs(Path(root))
        if cur is not None and os.path.normcase(os.path.abspath(str(cur))) != os.path.normcase(os.path.abspath(dirs[0])):
            try:
                with open(os.path.join(dirs[0], "task.json"), encoding="utf-8") as f:
                    done = (json.load(f) or {}).get("status") == "completed"
            except (OSError, ValueError):
                done = False
            if done:
                return [str(cur)]
    return dirs


def _is_light_dir(tdir, task_types):
    """A light-typed dir (debug/doc/experiment) holding no scope/scope.json; a sealed heavy task relabelled light keeps its scope check."""
    return (task_types.is_light(task_types.task_type(tdir))
            and not os.path.isfile(os.path.join(tdir, "scope", "scope.json")))


PATH_SESSION_RE = re.compile(r"(?m)^\s*PATH-SESSION:\s*(S\d+)/(quality|perf)\s*$")


def _path_session_refuse(tdir, prompt):
    """Path-mode task (path-handoff.json, not a stage child): plan L1 needs the cursor's `PATH-SESSION: <sid>/<session>` line (R2)."""
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import task_types
    cur = task_types.path_cursor(tdir)
    if cur is None:
        return
    name = os.path.basename(tdir.rstrip("/\\"))
    want = "%s/%s" % (cur[0], cur[1])
    nxt = ("add the line `PATH-SESSION: %s` to the plan dispatch; the cursor and the session context are printed by "
           "`python .laiath/scripts/epic.py context %s`." % (want, name))
    m = PATH_SESSION_RE.search(prompt)
    if not m:
        _deny("path-session-missing", "plan L1 blocked: path-mode task .laiath/tasks/%s is at session %s but the dispatch has no "
              "`PATH-SESSION:` line." % (name, want), nxt)
    got = "%s/%s" % (m.group(1), m.group(2))
    if got != want:
        _deny("path-session-cursor", "plan L1 blocked: the dispatch names `PATH-SESSION: %s` but the cursor of "
              ".laiath/tasks/%s is %s." % (got, name, want), nxt)


def _stage_io_refuse(tdir, prompt=""):
    """Deny plan L1 of an epic stage task (task.json meta.stage_id) whose S6 consumes miss (DA-50); of a path-mode task
    (path-handoff.json) whose S6p consumes miss or whose PATH-SESSION line is absent or not the cursor (R2).
    Delegates to `stage_io.py check S6|S6p`; other tasks and a clean check return silently."""
    try:
        with open(os.path.join(tdir, "task.json"), encoding="utf-8") as f:
            meta = (json.load(f) or {}).get("meta") or {}
    except Exception:
        return
    stage = "S6"
    if not (isinstance(meta, dict) and meta.get("stage_id")):
        if not os.path.isfile(os.path.join(tdir, "path-handoff.json")):
            return
        stage = "S6p"
    script = os.path.join(HERE_ROOT, ".laiath", "scripts", "stage_io.py")
    r = subprocess.run([sys.executable, script, "check", stage, tdir],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("STAGE-IO ")]
    if r.returncode == 0 and not any(" missing:" in ln for ln in lines):
        if stage == "S6p":
            _path_session_refuse(tdir, prompt)
        return
    name = os.path.basename(tdir.rstrip("/\\"))
    miss = [ln for ln in lines if " missing:" in ln] or [(r.stderr or r.stdout).strip()[:400]]
    _deny("stage-inputs", "plan L1 blocked: %s task .laiath/tasks/%s is missing its %s stage inputs."
          % ("path-mode" if stage == "S6p" else "stage", name, stage),
          "fix the missing consumes, then re-dispatch `plan`; check with "
          "`python .laiath/scripts/stage_io.py check %s .laiath/tasks/%s`." % (stage, name),
          "Missing:\n  %s" % "\n  ".join(miss[:12]))


def _pr_review_plan_check(tdir):
    """pr-review plan L1 needs R1 (pr-scope.json) and R1b (intake, impact, reach) valid; the GGUF marker is irrelevant."""
    import pr_review  # inside the function: an import failure fails closed in the caller
    import pr_impact
    findings = list(pr_review.scope_findings(tdir)) + list(pr_impact.check_findings(tdir))
    if not findings:
        return
    name = os.path.basename(tdir.rstrip("/\\"))
    rel = ".laiath/tasks/" + name
    _deny("pr-review-scope", "plan L1 blocked: pr-review task %s has no valid R1 scope / R1b reach." % rel,
          "run R1 (`scope` agent writes %s/scope/pr-scope.json) and R1b (`python .laiath/scripts/pr_impact.py scan %s`, "
          "then scope/reach.json), then re-dispatch `plan`." % (rel, rel),
          "Findings:\n  %s" % "\n  ".join("%s: %s" % tuple(f) for f in findings[:12]))


def _check_pr_review_implement(b, text, root):
    """An implement dispatch on a pr-review task writes only drivers: a `wp/WP-V*.md` brief whose `## Files` all lie under the task dir (plan.md section 10)."""
    m = TASK_RE.search(b)
    if not m:
        return
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import task_types  # an import failure reaches the caller's fail-closed handling
    tdir = os.path.join(root, ".laiath", "tasks", m.group(1))
    if task_types.task_type(tdir) != "pr-review":
        return
    base = os.path.basename(b)
    prefix = ".laiath/tasks/%s/" % m.group(1)
    files = _files_paths(text)
    outside = [f for f in files if not f.replace("\\", "/").startswith(prefix)]
    if STAGE_BRIEF_RE.match(base):
        return  # a stage brief runs commands and names its files on a `Files:` line instead of a `## Files` section
    if not base.startswith("WP-V") or not files or outside:
        _deny("pr-review-implement", "pr-review task %s: implement writes only validation drivers (a `wp/WP-V*.md` brief, `## Files` all under %s)."
              % (m.group(1), prefix),
              "put the drivers under the task dir (e.g. `scenarios/`) in a `wp/WP-V*.md` brief and re-dispatch.",
              "Brief %s %s. The PR's own code is never edited."
              % (b, "names files outside the task dir: " + ", ".join(outside[:6]) if outside
                 else "is not a `WP-V*` brief or lists no `## Files` paths"))


FIX_BRIEF_RE = re.compile(r"^FIX[\w.+-]*\.md$", re.I)


def _check_path_order(b, root):
    """R2-ORDER: an implement dispatch on a path-mode task is denied only for a session-named brief of a pending session
    after the cursor, or (while a cursor exists) a brief that is not session-named, `FIX<n>.md` or `WP-V*`. Fail-open."""
    m = TASK_RE.search(b)
    if not m:
        return
    tdir = os.path.join(root, ".laiath", "tasks", m.group(1))
    hp = os.path.join(tdir, "path-handoff.json")
    if not os.path.isfile(hp):
        return
    try:
        sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
        import task_types
        with open(hp, encoding="utf-8") as f:
            ents = [e for e in ((json.load(f) or {}).get("stages") or []) if isinstance(e, dict)]
        fin = ("completed", "done", "skipped")
        ci = next((i for i, e in enumerate(ents) if e.get("status") not in fin and not e.get("skip")), None)
        if ci is None:
            return  # PATH-DONE: every brief passes
        cur = "%s/%s" % (ents[ci].get("stage"), ents[ci].get("session"))
        name = os.path.basename(b)
        bs = task_types.brief_session(name)
        bad = None
        if bs:
            for i, e in enumerate(ents):
                if (e.get("stage"), e.get("session")) == bs and i > ci and e.get("status") not in fin:
                    bad = "brief %s belongs to session %s/%s, which is pending after the cursor" % (name, bs[0], bs[1])
                    break
        elif not (FIX_BRIEF_RE.match(name) or name.startswith("WP-V")):
            bad = "brief %s is not named for a session (`WP-<sid><q|p><n>.md`), a `FIX<n>.md` or a `WP-V*` brief" % name
    except Exception as e:
        _note(e)
        return
    if bad:
        _deny("path-session-brief", "Path-mode task %s is at session %s: %s." % (m.group(1), cur, bad),
              "name the brief for the cursor session or a finished one (`WP-%s<q|p><n>.md`), or dispatch after the cursor "
              "advances; the cursor and session context: `python .laiath/scripts/epic.py context %s`."
              % (str(ents[ci].get("stage")), m.group(1)))


def _check_plan_scope(prompt, root, headless):
    """plan L1 dispatch needs plan.md or a valid scope.json in every task it names (plan.md D8/D9)."""
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import scope_validate
    import task_types  # inside the function: an import failure reaches the caller's fail-closed `except Exception`
    # HOOK-CHANGE-TRIAGE 2026-12-18: plan L1 checked every task dir named in the prompt, so a reference task dir next to the current task denied the dispatch; failure was "plan dispatch naming the current task plus a reference task dir denied on the reference task's cursor"; verdict: HOOK-WRONG; evidence: HG-001 row of 12-18-request-priority-s2s3.
    dirs = _plan_target_dirs(prompt, root)
    if not dirs:
        # HOOK-CHANGE-TRIAGE hook-message-contract: the plan-no-task NEXT told every task to dispatch scope before plan; failure was "light types (debug, doc, experiment, general) have no scope stage but NEXT sent them to scope"; verdict: HOOK-WRONG; evidence: the NEXT text sent light task types to the scope stage they do not have. Text only, decisions unchanged.
        nxt = ("run `python .laiath/scripts/task.py start <dir>`, then for a heavy type (model-enable, feature-enable, untyped) "
               "dispatch `scope` (`subagent_type: scope`) first, then `plan`; a light type goes to `plan` directly.")
        m = TASK_PATH_RE.search(prompt)
        if m:
            name = m.group(1)
            nxt = "%s; if %s is the task, run `python .laiath/scripts/task.py start %s` first." % (
                nxt[:-1], name, name)
        _deny("plan-no-task", "plan L1 blocked: no task is named in the prompt and no current task is set.", nxt)
    for d in dirs:
        if _is_light_dir(d, task_types):
            continue
        if task_types.task_type(d) == "pr-review":
            _pr_review_plan_check(d)
            _stage_io_refuse(d, prompt)
            continue
        _scope_check_dir(d, root, headless, scope_validate)
        _stage_io_refuse(d, prompt)


def _check_enable_flow(prompt, root, headless, agent):
    """scope/plan dispatch is held until the start-of-task stages S0 (typed task) and S0b (host readiness) are done (S1 platforms-input no longer holds a dispatch)."""
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import scope_validate
    import stage_io
    dirs = _task_dirs(prompt, root)
    if not dirs and agent == "scope":
        _deny("scope-no-task", "scope blocked: no task is named in the prompt and no current task is set.",
              "create a typed task first: `python .laiath/scripts/task.py create --type <model-enable|feature-enable|...>`.",
              "Stage order: `python .laiath/scripts/stage_io.py order --brief`.")
    for d in dirs:
        if not scope_validate.enable_flow_required(d):
            continue
        sid, line = stage_io.next_stage(d)
        # S1 (platforms-input) no longer holds a dispatch: its measured profile is GPU-only (user decision 2026-11-24: an NPU task needs no profile measure)
        if sid in ("S0", "S0b"):
            name = os.path.basename(d.rstrip("/\\"))
            _deny("start-stages", "%s blocked: .laiath/tasks/%s has not finished the start-of-task stages (S0 typed task, S0b host readiness)."
                  % (agent, name),
                  "complete the next stage, then re-dispatch.", "Next stage:\n%s" % line)


GGUF_MARKER_RE = re.compile(r"(?m)^GGUF-ANALYSIS:\s*\S*\.laiath/tasks/([\w.-]*[\w])")


def _gguf_marker_admits(prompt, root):
    """True when the prompt's `GGUF-ANALYSIS:` line names a task that still needs its analysis (plan.md C4)."""
    import scope_validate
    m = GGUF_MARKER_RE.search(prompt)
    if not m:
        return False
    d = os.path.join(root, ".laiath", "tasks", m.group(1))
    return (os.path.isfile(os.path.join(d, "task.json")) and scope_validate.gguf_stage_required(d)
            and bool(scope_validate.gguf_analysis_findings(d)))


EPIC_MARKER_RE = re.compile(r"(?m)^EPIC-PLAN:\s*\S*\.laiath/tasks/([\w.-]+)")


def _check_epic_marker(prompt, root):
    """External epic driver, session 0 `EPIC-PLAN:` dispatch (LAIATH_EPIC_DRIVER=external): a binding check on top of the ordinary plan
    checks, never a bypass. Denies unless this is session 0 (LAIATH_EPIC_SESSION == "0") on its own task, not an
    sK child, with no plan.md and a scope.json carrying a non-empty roadmap (s0 ran its start stages and scope)."""
    if os.environ.get("LAIATH_EPIC_DRIVER") != "external":
        return
    m = EPIC_MARKER_RE.search(prompt)
    if not m:
        return
    name = m.group(1)
    rel = ".laiath/tasks/" + name
    d = os.path.join(root, ".laiath", "tasks", name)
    fix = ("EPIC-PLAN is the session-0 mapping of scope.roadmap: run the start stages, GGUF analysis and scope on %s "
           "first, then dispatch plan with the EPIC-PLAN line on that task only." % rel)

    def bad(item):
        _deny("epic-plan-bind", "plan L1 blocked: EPIC-PLAN dispatch on %s refused: %s." % (rel, item), fix)

    sess = os.environ.get("LAIATH_EPIC_SESSION")
    if sess != "0":
        bad("LAIATH_EPIC_SESSION is %s (EPIC-PLAN is admitted only in session 0)" % ("unset" if sess is None else repr(sess)))
    if not os.path.isfile(os.path.join(d, "task.json")):
        bad("%s/task.json does not exist" % rel)
    norm = lambda p: os.path.normcase(os.path.abspath(p))
    if any(norm(x) != norm(d) for x in _task_dirs(prompt, root)):
        bad("the prompt names a task other than %s" % rel)
    try:
        with open(os.path.join(d, "task.json"), encoding="utf-8") as f:
            meta = (json.load(f) or {}).get("meta")
    except (OSError, ValueError):
        meta = None
    if isinstance(meta, dict) and meta.get("epic_tests"):
        bad("the task carries meta.epic_tests (an sK session)")
    ep = os.path.join(d, "epic-plan.json")
    if os.path.isfile(ep):
        try:
            with open(ep, encoding="utf-8") as f:
                parent = (json.load(f) or {}).get("parent")
        except (OSError, ValueError, AttributeError):
            parent = None
        if parent:
            par = parent if os.path.isabs(parent) else os.path.join(root, parent)
            if norm(par) != norm(d):
                bad("epic-plan.json parent %s names another task" % parent)
    if os.path.exists(os.path.join(d, "plan.md")):
        bad("%s/plan.md already exists" % rel)
    road = None
    try:
        with open(os.path.join(d, "scope", "scope.json"), encoding="utf-8") as f:
            road = (json.load(f) or {}).get("roadmap")
    except (OSError, ValueError, AttributeError):
        pass
    if not (isinstance(road, list) and road):
        _deny("epic-plan-bind", "plan L1 blocked: EPIC-PLAN dispatch on %s refused: scope/scope.json is missing or has no "
              "roadmap." % rel,
              "run the start stages, GGUF analysis and scope on %s first; EPIC-PLAN maps scope.roadmap" % rel)


def _check_scope_gguf(prompt, root, headless):
    """scope dispatch on a GGUF task is held until gguf-analysis.md is complete (plan.md C4)."""
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import scope_validate
    for d in _task_dirs(prompt, root):
        if not scope_validate.gguf_stage_required(d):
            continue
        findings = scope_validate.gguf_analysis_findings(d)
        if not findings:
            continue
        name = os.path.basename(d.rstrip("/\\"))
        rel = ".laiath/tasks/" + name
        reg = ""
        if headless:
            reg = ("Headless: register first `python .laiath/scripts/subtasks.py add --title \"gguf analysis %s\" "
                   "--owner plan`, then put the line `SUBTASK: t<N>` in the plan prompt.\n" % name)
        _deny("gguf-analysis", "scope blocked: %s is a GGUF task and has no complete gguf-analysis.md." % rel,
              "dispatch the `plan` agent (`subagent_type: plan`) with a prompt line "
              "`GGUF-ANALYSIS: %s` to write `%s/gguf-analysis.md`, then re-dispatch `scope`." % (rel, rel),
              "%sFindings:\n  %s" % (reg, "\n  ".join(findings)))


def _check_deferred_settled(b, root):
    """RT-30 / C-ROUTE-GUARD: no implement dispatch while a scope-deferred item is unsettled in plan.md."""
    td = os.path.join(root, ".laiath", "tasks", TASK_RE.search(b).group(1))
    try:
        import validation_lint
        findings = validation_lint.deferred_settlement_findings(td)
    except Exception as e:
        _note(e)
        _deny("deferred-check-error", "implement blocked: deferred-settlement check error %s: %s" % (type(e).__name__, e))
    if findings:
        _deny("deferred-unsettled", "implement blocked: a scope item deferred to design is not settled in plan.md.",
              "spawn `plan` to settle it (decision + basis in `Deferred decisions`, plan_decision appended to scope.json); "
              "main never decides it.",
              "Findings: %s" % "; ".join("%s: %s" % (f[0], f[2]) for f in findings[:12]))


SCOPE_LINE_RE = re.compile(r"(?m)^\s*SCOPE:\s*\S")
RUNNER_CLASS_RE = re.compile(r"(?m)^\s*RUNNER-CLASS:\s*`?([\w-]+)`?\s*$")


def _emit_context(ctx):
    """Print an additionalContext-only (allow) output; nothing when `ctx` is empty."""
    if ctx:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": ctx}}, ensure_ascii=False))


def _sonnet_runner_classes():
    """Class names of the sonnet-required table in docs/harness/executor-vs-runner.md section 4; empty set when unreadable."""
    try:
        with open(os.path.join(HERE_ROOT, "docs", "harness", "executor-vs-runner.md"), encoding="utf-8") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return set()
    m = re.search(r"(?ms)^## 4\. .*?(?=^## \d)", text)
    sec = m.group(0) if m else ""
    return set(re.findall(r"(?m)^\|\s*`([\w-]+)`\s*\|", sec))


def _check_runner_class(agent, ti):
    """Deny a `RUNNER-CLASS:` dispatch of a sonnet-required class whose `model` is not sonnet; no line passes."""
    m = RUNNER_CLASS_RE.search(ti.get("prompt") or "")
    if not m or m.group(1) not in _sonnet_runner_classes():
        return
    model = str(ti.get("model") or "").strip().lower()
    if model != "sonnet":
        _deny("runner-class-model", "%s dispatch names `RUNNER-CLASS: %s`, a class that needs a sonnet model, but model is %s."
              % (agent, m.group(1), repr(model) if model else "not set"),
              'repeat the dispatch with `model: "sonnet"` (rule: docs/harness/executor-vs-runner.md section 4).')


def _decide(data):
    if data.get("tool_name") not in ("Task", "Agent"):
        return
    ti = data.get("tool_input") or {}
    agent = (ti.get("subagent_type") or "").strip()
    headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"
    if agent == "scope":
        try:
            sp = (ti.get("prompt") or "").replace("\\", "/")
            sr = os.path.abspath(os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or os.getcwd())
            sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
            _check_enable_flow(sp, sr, headless, "scope")
            _check_scope_gguf(sp, sr, headless)
            import task_types
            for d in _task_dirs(sp, sr):
                if _is_light_dir(d, task_types):
                    t = task_types.task_type(d)
                    _deny("scope-light-task", "scope blocked: .laiath/tasks/%s is a light `%s` task and needs no scope."
                          % (os.path.basename(d.rstrip("/\\")), t),
                          ("dispatch only these agents for a `%s` task: %s." % (t, ", ".join(task_types.agents(t)))
                           if task_types.agents(t) else "a `%s` task has no fixed pipeline: dispatch the agents the work needs." % t))
        except SystemExit:
            raise
        except Exception as e:
            _note(e)
            _deny("gguf-check-error", "scope blocked: GGUF-analysis check error %s: %s" % (type(e).__name__, e))
    if agent in ("plan", "implement"):
        try:
            _check_dod((ti.get("prompt") or "").replace("\\", "/"),
                       os.path.abspath(os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or os.getcwd()), agent)
        except SystemExit:
            raise
        except Exception as e:
            _note(e)
    if agent == "plan":
        try:
            pr = (ti.get("prompt") or "").replace("\\", "/")
            rt = os.path.abspath(os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or os.getcwd())
            sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
            _check_epic_marker(pr, rt)
            if not _gguf_marker_admits(pr, rt):
                _check_enable_flow(pr, rt, headless, "plan")
                _check_plan_scope(pr, rt, headless)
        except SystemExit:
            raise
        except Exception as e:
            _note(e)
            _deny("scope-check-error", "plan L1 blocked: scope check error %s: %s" % (type(e).__name__, e))
    scope_warn = None
    if agent in ("runner", "executor"):
        _check_runner_class(agent, ti)
        if not SCOPE_LINE_RE.search(ti.get("prompt") or ""):
            scope_warn = ("dispatch-gate note: this %s prompt has no `SCOPE:` line (for example `SCOPE: no command at or above the executor threshold`); "
                          "add one so the run's bound is fixed at dispatch (docs/harness/executor-vs-runner.md section 12)." % agent)
    if agent not in ("implement", "debug") and not (headless and agent in SUBTASK_AGENTS):
        _emit_context(scope_warn)
        return
    prompt = (ti.get("prompt") or "").replace("\\", "/")
    briefs = sorted(set(BRIEF_RE.findall(prompt)))

    root = os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or os.getcwd()
    root = os.path.abspath(root)
    os.chdir(root)
    sys.path.insert(0, os.path.join(HERE_ROOT, ".laiath", "scripts"))
    import subtasks
    from pathlib import Path
    import os as _os, sys as _sys
    _d = _os.path.dirname(_os.path.abspath(__file__))
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    import _task_pointer as _tp
    import check_verdict

    _check_escalate(agent, prompt, briefs, root, check_verdict, subtasks)
    if agent != "implement" and not (headless and agent in SUBTASK_AGENTS):
        return
    if agent != "implement":
        cur_dir = None
        try:
            cur = _tp.current_task_path(root)
            cur_dir = str(cur) if cur is not None else None
        except Exception as e:
            _note(e)
        _decide_subtask(agent, prompt, subtasks, root, cur_dir)
        _emit_context(scope_warn)
        return

    if len(briefs) >= 2:
        _deny("multi-brief", "One implement agent per work package; this dispatch cites %d briefs." % len(briefs),
              "dispatch one implement per brief (parallel is fine).", "Briefs:\n  " + "\n  ".join(briefs))

    ledger = None
    try:
        p = subtasks.resolve_subtasks_file()
        if p.is_file():
            ledger = subtasks.load_ledger(p)
    except (subtasks.SubtasksError, ValueError) as e:  # ValueError: corrupt ledger JSON
        _note_ledger(subtasks, e)
        # No resolvable ledger: `subtasks.py add` would fail too, so a
        # "register first" deny would wedge main. Fail open for a cited brief.
        if len(briefs) == 1:
            return
        ledger = None

    if len(briefs) == 1:
        b = briefs[0]
        bp = os.path.join(root, b)
        if not os.path.isfile(bp):
            _deny("brief-missing", "Brief not found: %s (resolved under %s)." % (b, root),
                  "correct the `WP-BRIEF:` path to an existing brief file and repeat the dispatch.")
        if ledger is None or subtasks.find_item_by_brief(ledger, b) is None:
            n = "<N>"
            try:
                with open(bp, encoding="utf-8", errors="replace") as f:
                    m = EST_RE.search(f.read(4000))
                if m:
                    n = m.group(1)
            except OSError:
                pass
            stem = os.path.splitext(os.path.basename(b))[0]
            _deny("brief-unregistered", "Brief %s is not registered (or its subtask is cancelled, e.g. split)." % b,
                  "register it: python .laiath/scripts/subtasks.py add --title %s --owner implement --brief %s --est-calls %s"
                  % (stem, b, n))
        try:
            with open(bp, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as e:
            _note(e)
            return
        _check_lite(b, root)
        ctx = _check_redteam(b, root, ledger)
        _check_deferred_settled(b, root)
        _check_level2(b, text)
        _check_stage_long_rows(b, text)
        _check_pr_review_implement(b, text, root)
        _check_path_order(b, root)
        if ctx:
            out = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": ctx}}
            print(json.dumps(out, ensure_ascii=False))
        return

    # zero briefs cited
    in_use = bool(ledger) and any(it.get("brief") for it in (ledger.get("items") or {}).values())
    if not in_use:
        dirs = [os.path.join(root, ".laiath", "tasks", t) for t in set(TASK_RE.findall(prompt))]
        cur = _tp.current_task_path(root)
        if cur is not None:
            dirs.append(str(cur))
        in_use = any(glob.glob(os.path.join(d, "wp", "*.md")) for d in dirs)
    if in_use:
        pend = [(k, it) for k, it in ((ledger or {}).get("items") or {}).items()
                if it.get("owner") == "implement" and it.get("status") == "pending" and not it.get("brief")]
        extra = ""
        if pend:
            extra = ("\nPending implement items without a brief: %s. Attach the brief: `python "
                     ".laiath/scripts/subtasks.py edit tN --brief <path> --est-calls N` (do not add a new item)."
                     % ", ".join("%s (%s)" % (k, it.get("title", "")) for k, it in pend))
        _deny("no-wp-brief", "This task uses per-package briefs but the dispatch cites no `WP-BRIEF:` line.",
              "add exactly one line `WP-BRIEF: .laiath/tasks/<task>/wp/<WP>.md` to the dispatch prompt.", extra.strip())


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--check-briefs":
        _check_briefs_cli(sys.argv[2])
    if len(sys.argv) >= 2 and sys.argv[1] == "--check-briefs":
        print("usage: implement-dispatch-gate.py --check-briefs <task_dir>", file=sys.stderr)
        sys.exit(2)
    if _herr is None:
        print(json.dumps({"systemMessage": f"HOOK-ERROR implement-dispatch-gate helper-import {_HERR_IMPORT_ERR}"}))
        sys.exit(0)
    data = None
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not raw.strip():     # direct run with no payload (the harness always sends JSON): nothing to gate
            sys.exit(0)
        data = json.loads(raw)
    except SystemExit:
        raise
    except Exception as e:
        _herr.hook_error("implement-dispatch-gate", e, None, "open")
    global _PAYLOAD
    _PAYLOAD = data
    try:
        import _task_pointer as _tpp
        _tpp.set_payload(data)
    except ImportError:
        pass
    try:
        _herr.fault_point("implement-dispatch-gate")
        _decide(data)
    except SystemExit:
        raise
    except Exception as e:
        if not _no_ledger_location(e):      # no ledger location is a normal session state, never a hook error
            _herr.hook_error("implement-dispatch-gate", e, data, "open")
    sys.exit(0)


if __name__ == "__main__":
    main()
