#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SubagentStop hook (matcher `debug`) and TeammateIdle hook (teammate name `^debug`): capture-first gate
for hang / timeout / suspect FAILs.

A debug stop is blocked when its dispatch (and resume) messages carry a hang / timeout / suspect
trigger (a run record of a named testset case, or a `[validation_status] STUCK|TIMEOUT|SUSPECT`
machine line that is this task's own run evidence, in any leg: plan.md 16.4; a join / deadline miss alone
never triggers) and the transcript shows none of the ways (a)-(e) (plan.md 7.2 C-GATE):
  (a) before the first edit a Read / Grep / Glob / Bash input names the run's capture dir;
  (b) before the first edit a Bash `proc_snapshot.py hang|gpu|sample` returned a
      `LIVE-CAPTURE kind=... dir=<real dir>` line;
  (c) a `WAITING ON EXPERIMENT` handback naming `proc_snapshot.py hang|gpu|sample` (or a debug-graph.json
      write of it); the leg resumed after it is met;
  (d) a debug-graph.json (named in the prompt or written) has a done proc_snapshot entry with raw_data_path;
  (e) the last report is a refusal: `CAPTURE-FIRST-UNMET: <why>` + `NEXT: debug <case id> <run log>`.
Every unmet stop blocks (no block cap, no counter file). Prose words alone never trigger.
`[validation_status] TIMEOUT-SIGNAL` arms live capture-first like TIMEOUT (own-run rule, D46).
Dump-cite gate (plan.md 17.5, D44): an own-run `[validation_status] CAPTURE kind=moment` or `[laiath] DEADLINE-MISS`
line, or a current-task run record with a `moment` field, blocks a stop with `MOMENT-UNREAD <dir|reason>` unless,
before the agent's first Edit/Write/MultiEdit/NotebookEdit of any file (debug-graph.json included; no write: the end
of the transcript), status ok/partial: a Read/Grep/Glob/Bash input names the `moment/` dump dir (or a tool_result holds
a `[laiath] MOMENT-ROW` line), status failed/unknown: the agent's own text (or the first write) quotes the `reason=`
value verbatim. Same legs as the live-capture rule. Keys on these tokens only, never on a feature log line.
A TeammateIdle payload (teammate_name, transcript_path) is judged the same way and blocks by exit 2 with the
reason on stderr; SubagentStop keeps the JSON block. With a trigger, a pending / running entry of a
debug-graph[-N].json the transcript wrote must launch through validation_status.py run|exec or proc_snapshot.py
hang|gpu|sample unless it carries `"launches": false`; else the stop is blocked with `RAW-EXPERIMENT <id>`.
Fails open (HOOK-ERROR systemMessage, exit 0) on any error. Stdlib only; runs under `python -I -S`.
"""

import importlib.util
import io
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_HERR_IMPORT_ERR = None
try:
    import _hook_errors as _herr
    import _handback
except Exception as _e:  # never exit at module level
    _herr = None
    _HERR_IMPORT_ERR = f"{type(_e).__name__}: {_e}"

NAME = "debug-capture-gate"
HERE = os.path.dirname(os.path.abspath(__file__))
HERE_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

EDIT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")
READ_TOOLS = ("Read", "Grep", "Glob", "Bash")
GRAPH = "debug-graph.json"
GRAPH_NAME_RE = re.compile(r"^debug-graph(-[0-9]+)?\.json$")
GRAPH_FIND_RE = re.compile(r"[^\s'\"`()<>]*debug-graph(?:-[0-9]+)?\.json")
TEAMMATE_RE = re.compile(r"^debug")
CAP_RE = re.compile(r"proc_snapshot\.py[\"']?\s+(hang|gpu|sample)\b")
RUN_RE = re.compile(r"validation_status\.py[\"']?\s+(run|exec)\b")
RESULT_RE = re.compile(r"^\s*LIVE-CAPTURE kind=\S+.*?\bdir=(\S+)", re.M)
UNMET_RE = re.compile(r"^CAPTURE-FIRST-UNMET:", re.M)
NEXT_RE = re.compile(r"^NEXT: debug \S+", re.M)
# Own machine-line patterns (never the bare TIMEOUT or the prose patterns of LIVE_CAPTURE_TRIGGERS).
MACHINE = (
    ("hang", re.compile(r"\[validation_status\] STUCK")),
    ("timeout", re.compile(r"\[validation_status\] TIMEOUT|\[validation_status\] TIMEOUT-SIGNAL"
                           r"|timeout-no-stuck-evidence")),
    ("suspect", re.compile(r"\[validation_status\] SUSPECT|state=suspect")),
    ("moment", re.compile(r"\[validation_status\] CAPTURE kind=moment\b|\[laiath\] DEADLINE-MISS")),
)
GATED = ("hang", "timeout", "suspect")  # live capture-first keys; "moment" arms the dump-cite gate only
MOMENT_CAP_RE = re.compile(r"\[validation_status\] CAPTURE kind=moment\b")
MOMENT_ANY_RE = MACHINE[3][1]
MOMENT_ROW_RE = re.compile(r"\[laiath\] MOMENT-ROW site=[A-Za-z_]")
MOMENT_PATH_RE = re.compile(r"runs/[^\s'\"]*?moment\b")

_PAYLOAD = None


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


def _norm(s):
    return str(s).replace("\\", "/")


def _load_inject():
    """Import inject-subagent-context.py by path (its import rewires stdout on win32: shield it)."""
    path = os.path.join(HERE, "inject-subagent-context.py")
    spec = importlib.util.spec_from_file_location("inject_subagent_context_for_gate", path)
    mod = importlib.util.module_from_spec(spec)
    saved = sys.stdout
    sys.stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.stdout = saved
    return mod


def _text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _parse(tpath):
    """(user text messages, tool_use blocks in order, {tool_use_id: result text}, handback messages,
    [(index of the next tool_use, assistant text)] with each handback message also listed at its own index)."""
    msgs, uses, results, handbacks, atext = [], [], {}, [], []
    with open(tpath, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            content = (rec.get("message") or {}).get("content", rec.get("content"))
            if rec.get("type") == "user":
                if isinstance(content, str):
                    msgs.append(content)
                elif isinstance(content, list):
                    txt = _text(content)
                    if txt:
                        msgs.append(txt)
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "tool_result":
                            results[b.get("tool_use_id")] = _text(b.get("content"))
            elif rec.get("type") == "assistant" and isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str):
                        atext.append((len(uses), b["text"]))
                    elif isinstance(b, dict) and b.get("type") == "tool_use" and isinstance(b.get("input"), dict):
                        uses.append(b)
                        if b.get("name") == "SubagentHandback" and isinstance(b["input"].get("message"), str):
                            handbacks.append(b["input"]["message"])
                            atext.append((len(uses) - 1, b["input"]["message"]))
    return msgs, uses, results, handbacks, atext


def _task_part(msg):
    """The dispatch's own request: after the injected context (`## Your Task`), else the whole message."""
    i = msg.rfind("## Your Task")
    return msg[i:] if i >= 0 else msg


def _target(inp):
    return _norm(inp.get("file_path") or inp.get("path") or inp.get("notebook_path") or "")


def _is_graph(path):
    return bool(GRAPH_NAME_RE.match(path.rsplit("/", 1)[-1]))


def _first_edit(uses):
    for i, b in enumerate(uses):
        if b.get("name") in EDIT_TOOLS and not _is_graph(_target(b["input"])):
            return i
    return len(uses)


def _strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)


def _cap_root(d):
    """Capture root of a dir: its path component ending `-capture`, else the whole normalised path."""
    d = _norm(d).strip()
    if not d or d == "-" or d.startswith("<") or d.endswith(".jsonl"):
        return ""
    for part in d.split("/"):
        if part.endswith("-capture"):
            return part
    return d.rstrip("/")


def _roots(text, record_dirs):
    dirs = list(record_dirs)
    for ln in text.splitlines():
        m = re.match(r"\s*Capture evidence:\s*(\S+)", ln)
        if m:
            dirs.append(m.group(1))
        if "CAPTURE" in ln:
            dirs.extend(re.findall(r"\bdir=(\S+)", ln))
    out = []
    for d in dirs:
        r = _cap_root(d)
        if r and r not in out:
            out.append(r)
    return out


def _task_rel(mod, repo, prompt):
    for name in re.findall(r"\.laiath[\\/]+tasks[\\/]+([^\\/\s'\"`)]+)", prompt):
        name = re.sub(r"[^A-Za-z0-9-]+$", "", name)
        if name and os.path.isdir(os.path.join(repo, ".laiath", "tasks", name)):
            return ".laiath/tasks/" + name
    try:
        import _task_pointer as _tp
        return _tp.read_current_task(repo, _PAYLOAD)
    except ImportError:
        return mod.get_current_task(repo)


RUNS_SCAN_MAX = 200  # newest run logs searched for a quoted machine line (bounded)


def _machine_keys(text):
    return {k for k, rx in MACHINE if rx.search(text)}


def _reads_runs(b, task_rel):
    """True when a tool_use reads this task's run evidence or runs validation_status.py on this task."""
    if b.get("name") not in READ_TOOLS:
        return False
    blob = _norm("\n".join(_strings(b["input"])))
    if task_rel + "/runs/" in blob:
        return True
    if b.get("name") == "Bash" and re.search(r"validation_status\.py[\"']?\s+(run|wait|exec)\b", blob):
        base = re.escape(task_rel.rsplit("/", 1)[-1])
        return task_rel in blob or bool(re.search(r"(?<![\w.\-])" + base + r"(?![\w.\-])", blob))
    return False


def _run_log_texts(repo, task_rel):
    runs = os.path.join(repo, *task_rel.split("/"), "runs")
    try:
        names = [n for n in os.listdir(runs) if n.endswith(".log")]
    except OSError:
        return
    paths = [os.path.join(runs, n) for n in names]
    paths.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for p in paths[:RUNS_SCAN_MAX]:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                yield f.read()
        except OSError:
            continue


def _moment_lines(text):
    return [ln.strip() for ln in text.splitlines() if MOMENT_ANY_RE.search(ln)]


def _own_run_keys(repo, task_rel, prompt, uses, results, mlines=None):
    """Machine-line keys that are this task's own run evidence (never a line quoted from elsewhere).

    Own-run moment lines (CAPTURE kind=moment, DEADLINE-MISS) are appended to `mlines` when it is a list.
    """
    mlines = [] if mlines is None else mlines
    keys = set()
    if not task_rel:
        return keys
    task_rel = _norm(task_rel).rstrip("/")
    # (i) the result of a tool_use that reads this task's runs/ or runs validation_status.py on it
    for b in uses:
        if _reads_runs(b, task_rel):
            res = results.get(b.get("id"), "")
            keys |= _machine_keys(res)
            mlines.extend(_moment_lines(res))
    # (ii) a user-text line (any leg) that occurs verbatim in one of this task's run logs
    lines = {ln.strip() for ln in prompt.splitlines() if _machine_keys(ln)}
    lines.discard("")
    for text in _run_log_texts(repo, task_rel) if lines else ():
        for ln in [x for x in lines if x in text]:
            keys |= _machine_keys(ln)
            mlines.extend(_moment_lines(ln))
            lines.discard(ln)
        if not lines:
            break
    return keys


def _case_ids(mod, repo, task_rel, prompt):
    ids = re.findall(r"\bcase=([\w.\-]+)", prompt)
    if task_rel:
        ts = mod.read_file_content(repo, task_rel + "/validation-testset.yaml") or ""
        for i in re.findall(r"^\s*-\s*id:\s*[\"']?([A-Za-z0-9_.\-]+)", ts, re.M):
            if re.search(r"(?<![\w-])" + re.escape(i) + r"(?![\w-])", prompt):
                ids.append(i)
    return list(dict.fromkeys(ids))


def _graph_met(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return False
    stack = [data]
    while stack:
        v = stack.pop()
        if isinstance(v, dict):
            cmd, raw = v.get("command"), v.get("raw_data_path")
            if (isinstance(cmd, str) and CAP_RE.search(cmd) and v.get("status") == "done"
                    and isinstance(raw, str) and raw.strip()):
                return True
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)
    return False


def _write_text(b):
    inp = b["input"]
    parts = [inp.get("content"), inp.get("new_string")]
    parts += [e.get("new_string") for e in (inp.get("edits") or []) if isinstance(e, dict)]
    return "\n".join(s for s in parts if isinstance(s, str))


def _json_or_none(text):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _raw_entries(repo, uses):
    """Ids of pending / running entries of a graph the transcript wrote whose command is a raw run.

    The graph file on disk is read first; the last parseable Write `content` is the fallback.
    """
    written = {}
    for b in uses:
        if b.get("name") in EDIT_TOOLS and _is_graph(_target(b["input"])):
            t = _target(b["input"])
            written.setdefault(t, None)
            if b.get("name") == "Write":
                data = _json_or_none(b["input"].get("content"))
                if data is not None:
                    written[t] = data
    ids = []
    for t, wdata in written.items():
        try:
            with open(t if os.path.isabs(t) else os.path.join(repo, t), encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = wdata
        stack = [data]
        while stack:
            v = stack.pop()
            if isinstance(v, dict):
                cmd = v.get("command")
                if (isinstance(cmd, str) and v.get("status") in ("pending", "running")
                        and v.get("launches") is not False
                        and not (RUN_RE.search(cmd) or CAP_RE.search(cmd))):
                    ids.append(str(v.get("id") or "<no id>"))
                stack.extend(v.values())
            elif isinstance(v, list):
                stack.extend(v)
    return list(dict.fromkeys(ids))


def _met(p, repo, all_text, roots, uses, results, handbacks):
    cut = _first_edit(uses)
    # (a) capture dir named before the first edit
    for b in uses[:cut]:
        if b.get("name") in READ_TOOLS:
            blob = _norm("\n".join(_strings(b["input"])))
            if any(r in blob for r in roots):
                return "a"
    # (b) own proc_snapshot run with a real capture dir
    for b in uses[:cut]:
        if b.get("name") == "Bash" and CAP_RE.search(str(b["input"].get("command", ""))):
            for m in RESULT_RE.finditer(results.get(b.get("id"), "")):
                d = m.group(1)
                if d != "-" and not d.startswith("<"):
                    return "b"
    # (c) WAITING ON EXPERIMENT naming the capture (message, or a debug-graph.json write)
    graph_writes = [b for b in uses if b.get("name") in EDIT_TOOLS and _is_graph(_target(b["input"]))]
    for msg in handbacks:
        if "WAITING ON EXPERIMENT" in msg and (
                CAP_RE.search(msg) or any(CAP_RE.search(_write_text(w)) for w in graph_writes)):
            return "c"
    # (d) a graph named in the prompt or written whose capture experiment is done
    names = GRAPH_FIND_RE.findall(all_text)
    names += [_target(w["input"]) for w in graph_writes]
    for n in dict.fromkeys(_norm(x) for x in names):
        path = n if os.path.isabs(n) else os.path.join(repo, n)
        if _graph_met(path):
            return "d"
    # (e) refused report
    report = _handback.report_text(p)
    if UNMET_RE.search(report) and NEXT_RE.search(report):
        return "e"
    return None


def _first_write(uses):
    """Index of the first theorizing write: any edit tool, debug-graph.json included; else len(uses)."""
    for i, b in enumerate(uses):
        if b.get("name") in EDIT_TOOLS:
            return i
    return len(uses)


def _cap_info(ln):
    out = {}
    for k in ("status", "dir", "reason"):
        m = re.search(r"\b" + k + r"=(\S+)", ln)
        out[k] = m.group(1) if m else ""
    out["status"] = out["status"] or "unknown"
    return out


def _record_moments(repo, task_rel, ids):
    """`moment` field of the newest run record of each named case (validation-runs / validation-pending)."""
    newest = {}
    for name in ("validation-runs.jsonl", "validation-pending.jsonl"):
        try:
            with open(os.path.join(repo, *task_rel.split("/"), name), encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            continue
        for ln in lines:
            rec = _json_or_none(ln)
            if isinstance(rec, dict) and rec.get("case") in ids:
                ts = str(rec.get("timestamp") or "")
                if rec["case"] not in newest or ts >= newest[rec["case"]][0]:
                    newest[rec["case"]] = (ts, rec)
    out = []
    for _ts, rec in newest.values():
        m = rec.get("moment")
        if isinstance(m, dict):
            out.append({"status": str(m.get("status") or "unknown"), "dir": str(m.get("dir") or ""),
                        "reason": str(m.get("reason") or "")})
    return out


def _moment_infos(mlines, rec_moments):
    """Distinct {status, dir, reason} of the run's moment dumps; a DEADLINE-MISS line alone counts as ok."""
    infos = [_cap_info(ln) for ln in mlines if MOMENT_CAP_RE.search(ln)] + list(rec_moments)
    if not infos and mlines:
        infos = [{"status": "ok", "dir": "", "reason": ""}]
    out = []
    for i in infos:
        if i not in out:
            out.append(i)
    return out


def _moment_met(info, uses, results, atext, cut):
    reason = info["reason"]
    if info["status"] in ("ok", "partial") or reason in ("", "-"):
        d = _norm(info["dir"]).rstrip("/")
        for b in uses[:cut]:
            if b.get("name") in READ_TOOLS:
                blob = _norm("\n".join(_strings(b["input"])))
                if (d and d != "-" and not d.startswith("<") and d in blob) or MOMENT_PATH_RE.search(blob):
                    return True
                if MOMENT_ROW_RE.search(results.get(b.get("id"), "")):
                    return True
        return False
    texts = [t for i, t in atext if i <= cut]
    if cut < len(uses):
        texts.append(_write_text(uses[cut]))
    return any(reason in t for t in texts)


def _part(rid, what, nxt, details=(), stop="", tail=()):
    """One block cause: id, what failed, the one action, DETAIL lines, STOP, raw lines that follow (hand-back lines)."""
    return {"rid": rid, "what": what, "next": nxt, "details": list(details), "stop": stop, "tail": list(tail)}


FIRST_MAX_BYTES = 1300      # playbook R4: first-denial budget; a longer message moves its DETAIL to a file (R12)
LINE_MAX_BYTES = 400        # SID-009 M2: no line longer than this; a longer line moves the DETAIL to the file too


def _detail_file(ids, text):
    """Playbook R12: write the oversize detail to `.laiath/.option-pipeline/hook-detail/debug-capture-gate-<ids>.md` under the project;
    the project-relative path, or None when the write fails or LAIATH_HOOK_DETAIL_INLINE=1 (the detail then stays inline)."""
    if os.environ.get("LAIATH_HOOK_DETAIL_INLINE") == "1":
        return None
    try:
        root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in ids)[:60]
        rel = ".laiath/.option-pipeline/hook-detail/%s-%s.md" % (NAME, safe)
        full = os.path.join(root, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(text.rstrip("\n") + "\n")
        return rel
    except OSError:
        return None


def _compose(parts, again=False):
    """Hook message contract (SID-009 M1): verdict, NEXT on line 2, STOP, DETAIL, REF. Several causes share one message:
    the first cause owns line 1 and NEXT, the others follow as `ALSO:` and their DETAIL lines. A message over the first-denial
    budget or with a line over 400 bytes (one cause or several) keeps verdict, NEXT, STOP and ALSO inline and moves the DETAIL and hand-back lines to a detail file."""
    if not parts:
        return ""
    head = parts[0]
    ids = "+".join(x["rid"] for x in parts)
    what = " ".join(x["what"] for x in parts)
    out = [NAME + ": blocked" + (" again" if again else "") + " (" + ids + ") \u2014 " + what, "NEXT: " + head["next"]]
    stops = [x["stop"] for x in parts if x["stop"]]
    out += ["STOP: " + x for x in stops]
    out += ["ALSO: " + x["next"] for x in parts[1:]]
    rest = ["DETAIL: " + d for x in parts for d in x["details"]] + [ln for x in parts for ln in x["tail"]]
    full = "\n".join(out + rest)
    if len(full.encode("utf-8")) > FIRST_MAX_BYTES or any(len(ln.encode("utf-8")) > LINE_MAX_BYTES for ln in full.split("\n")):
        path = _detail_file(ids, "\n".join(rest))
        if path:
            return "\n".join(out + ["DETAIL: see " + path])
    return full


def _moment_unread(infos, uses, results, atext):
    """Block part `MOMENT-UNREAD <dir|reason>` when no dump of the run was read / cited before the first write."""
    if not infos:
        return None
    cut = _first_write(uses)
    if any(_moment_met(i, uses, results, atext, cut) for i in infos):
        return None
    i = infos[0]
    cited = i["status"] not in ("ok", "partial") and i["reason"] not in ("", "-")
    tok = i["reason"] if cited else (i["dir"] or "server log [laiath] MOMENT-ROW")
    nxt = ("quote `reason=" + i["reason"] + "` verbatim in your own text (it says why the engine left no dump) before your first "
           "write of any file (debug-graph.json included), then form the cause from it."
           if cited else
           "Read/Grep/Bash the dump under `" + (i["dir"] or "<capture dir>/moment") + "` (moment-<n>.txt) or the "
           "`[laiath] MOMENT-ROW` block of the server log before your first write of any file (debug-graph.json included), "
           "then form the cause from it.")
    return _part("MOMENT-UNREAD", "MOMENT-UNREAD " + tok + ": this run's engine moment dump (status=" + i["status"] + ") was not read.",
                 nxt, stop="if a write already came first, or the dump cannot be read, hand back `CAPTURE-FIRST-UNMET: <why>` + "
                 "`NEXT: debug <case id> <run log>` so a fresh debug starts from the dump.")


TREE_PATH = "debug_decision_tree"
TREE_CLAIM_RE = re.compile(r"^[ \t>*-]*Tree read:\s*\**\s*yes\b", re.I | re.M)
TREE_LINE_RE = re.compile(r"^[ \t>*-]*Tree read:", re.I | re.M)
REPORT_HEAD_RE = re.compile(r"^#{1,6}[ \t]+Debug Report\b", re.I | re.M)


def _tree_unread(uses, report, again=False):
    """Block part `TREE-UNREAD` once in two cases. (1) The report claims `Tree read: yes` and no tool call of the run touched the
    decision-tree skill dir (a Read, cat or Grep of it). (2) The report is the full report template (a `## Debug Report` heading) and
    carries no `Tree read:` line at all. Only these contradictions are judged: a report with `N/A` routing, a short return (no
    heading, e.g. `WAITING ON EXPERIMENT`) or no claim is never blocked, and a second stop is released (fail open)."""
    if again:
        return None
    if not TREE_CLAIM_RE.search(report or ""):
        if report and REPORT_HEAD_RE.search(report) and not TREE_LINE_RE.search(report):
            return _part("TREE-UNREAD", "the `## Debug Report` has no `Tree read:` line in its Symptom Routing section.",
                         "Read skills/debug/debug_decision_tree/SKILL.md and exactly one branches/<file>.md, then resend the report with "
                         "`Tree read: yes` and the real branch; or write `Tree read: N/A: <build/compile error | root cause already pinned: evidence>`.",
                         stop="this block is shown once; a full report without the line is not valid.")
        return None
    if any(TREE_PATH in s for b in uses for s in _strings(b.get("input"))):
        return None
    return _part("TREE-UNREAD", "the report says `Tree read: yes` but no tool call of this run read skills/debug/debug_decision_tree/.",
                 "Read skills/debug/debug_decision_tree/SKILL.md and exactly one branches/<file>.md, then resend the report with the real "
                 "branch; or change the line to `N/A: <build/compile error | root cause already pinned: evidence>`.",
                 stop="this block is shown once; a report that still claims a read that never happened is not valid.")


def _raw_part(raw):
    return _part("RAW-EXPERIMENT", "pending/running debug-graph entries launch a raw command: "
                 + "; ".join("RAW-EXPERIMENT " + i for i in raw) + ".",
                 "write its command as `validation_status.py run|exec <task> ...` (liveness watch + cap capture) or "
                 "`proc_snapshot.py hang|gpu|sample ...`.",
                 ['an entry that only reads a log or inspects statically carries "launches": false.'])


def _capture_part(keys, ids, roots, run_log, active):
    case = ids[0] if ids else "<case id>"
    two = ["CAPTURE-FIRST-UNMET: <why no live capture was possible>", "NEXT: debug " + case + " " + (run_log or "<run log>")]
    ways = ["before your first edit Read/Grep/Glob/Bash the run's capture dir (summary.json and the stacks); "
            "a liveness.jsonl series alone is not a capture",
            "end with WAITING ON EXPERIMENT naming `proc_snapshot.py hang ...` for the execution agent, runner (or write that experiment to "
            "debug-graph.json); the resumed leg after it is met",
            "be given a debug-graph.json whose proc_snapshot experiment is done with a non-empty raw_data_path"]
    what = ("trigger(s) " + ", ".join(keys) + "; case(s) " + (", ".join(ids) or "-") + "; capture evidence: "
            + (", ".join(roots) or "none recorded") + "; no live capture before a cause or an edit.")
    handback = ("DETAIL: way (e), no capture possible: hand back exactly these two lines and nothing else (a refused report carries "
                "no fix and no TESTSET-WRONG route; main runs the NEXT line as written):")
    if active:
        return _part("CAPTURE-FIRST", what,
                     "end your report with exactly the two hand-back lines below and nothing else (way (e)).",
                     ["or meet one of: (a) " + ways[0] + "; (b) run `proc_snapshot.py hang|gpu|sample ...` yourself (Bash) and "
                      "get a `LIVE-CAPTURE kind=... dir=<d>` result with a real dir (reading its source, grep, cat or --help does "
                      "not count); (c) " + ways[1] + "; (d) " + ways[2] + ".", handback[len("DETAIL: "):]],
                     "this stop is blocked every time until you capture or hand back the two lines.", two)
    return _part("CAPTURE-FIRST", what,
                 "run `proc_snapshot.py hang|gpu|sample ...` yourself (Bash) before your first edit and read the "
                 "`LIVE-CAPTURE kind=... dir=<d>` dir it prints (reading its source, grep, cat or --help does not count).",
                 ["other ways: (a) " + ways[0] + "; (c) " + ways[1] + "; (d) " + ways[2] + ".", handback[len("DETAIL: "):]],
                 "this stop is blocked every time until you capture or hand back the two lines.", two)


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
        print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {_HERR_IMPORT_ERR}"}))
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
    if not isinstance(p, dict):
        return
    teammate = p.get("hook_event_name") == "TeammateIdle" or "teammate_name" in p
    if teammate:
        if not TEAMMATE_RE.match(str(p.get("teammate_name") or "")):
            return
        tpath = p.get("transcript_path")
        p = dict(p, agent_transcript_path=tpath)  # report_text reads agent_transcript_path
    elif p.get("agent_type") != "debug":
        return
    else:
        tpath = p.get("agent_transcript_path")
    if not tpath or not os.path.isfile(tpath):
        return
    if not teammate and _live_children_now(p):
        return  # live child or background task: the capture evidence may still arrive; the live-work hold owns this stop
    if not teammate and _valid_pause_hit(p, "subagent", ("live-agent", "live-shell", "wait-line")):
        return  # live-only kinds; capture-first is a correctness check
    msgs, uses, results, handbacks, atext = _parse(tpath)
    all_text = "\n".join(msgs)
    prompt = "\n".join(_task_part(m) for m in msgs)
    repo = _root()
    mod = _load_inject()
    task_rel = _task_rel(mod, repo, prompt)
    keys = set()
    rec_dirs, mlines, rec_moments, ids = [], [], [], []
    if task_rel:  # no task: no trigger (fail open)
        keys |= _own_run_keys(repo, task_rel, prompt, uses, results, mlines)
        rkeys, rec_dirs = mod._live_capture_record_hits(repo, task_rel, prompt)
        keys.update(rkeys)
        ids = _case_ids(mod, repo, task_rel, prompt)
        rec_moments = _record_moments(repo, task_rel, ids)
    keys = [k for k in GATED if k in keys]
    infos = _moment_infos(mlines, rec_moments)
    report = _handback.report_text(p)
    again = bool(p.get("stop_hook_active"))
    tree_part = _tree_unread(uses, report, again)
    if not keys and not infos and tree_part is None:
        return
    way, cap_parts = None, []
    if keys:
        roots = _roots(all_text, rec_dirs)
        way = _met(p, repo, all_text, roots, uses, results, handbacks)
        raw = _raw_entries(repo, uses)
        if not (way == "e" or (way and not raw)):  # a refused report carries no experiment
            m = re.search(r"[^\s'\"`()<>]*runs[\\/][\w.\-]+\.log", prompt)
            if raw and way:
                cap_parts = [_raw_part(raw)]
            else:
                cap_parts = [_capture_part(keys, ids, roots, m.group(0) if m else "", bool(p.get("stop_hook_active")))]
                if raw:
                    cap_parts.append(_raw_part(raw))
    cap_reason = bool(cap_parts)
    refused = bool(UNMET_RE.search(report) and NEXT_RE.search(report))  # refusal way (e) also ends the dump gate
    moment_part = None if refused else _moment_unread(infos, uses, results, atext)
    moment_reason = moment_part is not None
    reason = _compose(cap_parts + ([moment_part] if moment_part else []) + ([tree_part] if tree_part else []), again)
    if again:                      # playbook R4: a repeat denial is the delta, at most 850 bytes
        reason = _herr.shape_repeat(NAME, reason)
    if not reason:
        return
    if teammate:  # TeammateIdle: exit 2 feeds stderr back and the teammate keeps working
        sys.stderr.write(reason.replace("\u2014", "-").encode("ascii", "replace").decode("ascii") + "\n")
        sys.exit(2)
    print(json.dumps({
        "decision": "block",
        "reason": reason,
    }, ensure_ascii=True))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        if _herr is None:
            print(json.dumps({"systemMessage": f"HOOK-ERROR {NAME} helper-import {_HERR_IMPORT_ERR}"}))
        else:
            _herr.hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
    sys.exit(0)
