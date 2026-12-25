#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stage 1 shadow replay: compare the run registry's main-thread live set with the transcript inference set at every Stop.

For each transcript the script replays the tool_use / tool_result / task-notification rows through the recorder row builders
(`run-registry-record.py` `rows_of`) into a temp registry under `.laiath/tmp/`, with row timestamps taken from the transcript rows
(line order +1 s when a row has no `timestamp`). At each main-thread Stop event it compares `_run_registry.main_live` with
`gate_replay.live_at` (the transcript inference timeline) and prints one disagreement row per stop. Writes only `--report` and `.laiath/tmp/`.

Replay approximations (documented, not hidden): a SubagentStart row is not replayed; sub-agent transcripts (`<stem>/subagents/agent-*.jsonl`
beside the main file or under a `--subagents-root`) are replayed with owner = agent id, merged by timestamp before each main row, and
create no stop events (a shard without such files is listed as missing in the report); a task
notification closes its id with a stop row (stands for SubagentStop and the shell exit marker); a `Monitor` call is not recorded;
the replay lifts the registry `CAP_BYTES` (2 MiB) in its own process only (the live hook keeps it), so the live-hook risk of
dropped launch rows once a real registry passes the cap is UNMEASURED by this replay.
`--adopt` (default off) lets `main_live` adopt sub-agent shell rows whose owner already stopped (stage 2; the
default report is the stage 1 report). `--live-runs <runs dir or sids> --transcripts <dir>` adds the live-session check (Measurement A).
Usage: python3 -I .laiath/scripts/run_registry_shadow.py --dir <transcript dir> [--dir ...] [--transcript <file> ...]
       [--subagents-root <project dir> ...] --report <path> [--adopt]
       [--live-runs <runs dir | sid ...> --transcripts <dir>]
"""
import argparse
import datetime
import importlib.util
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
HOOKS = os.path.join(ROOT, ".claude", "hooks")
SENS = (1800, 3600, 7200, 14400, 43200, 86400)
BASE_NO_OUT = None      # set in main from the module under test (reg.NO_OUT_S)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ts(o, prev):
    t = o.get("timestamp")
    if isinstance(t, str):
        try:
            return datetime.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return prev + 1.0


def _text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _read_rows(G, path):
    import json
    rows = []
    with open(path, "rb") as f:
        for i, b in enumerate(f.read().split(b"\n"), 1):
            if not b.strip():
                continue
            raw = b.decode("utf-8", errors="replace")
            try:
                o = json.loads(raw)
                if not isinstance(o, dict):
                    raise ValueError
            except ValueError:
                continue
            rows.append((i, raw, o))
    return rows


def find_subagent_files(path, roots):
    """Sorted, realpath-deduplicated `agent-*.jsonl` files of main transcript `path`: `<dir>/<stem>/subagents/` and `<root>/<stem>/subagents/`."""
    stem = os.path.splitext(os.path.basename(path))[0]
    seen, res = set(), []
    for base in [os.path.dirname(os.path.abspath(path))] + list(roots):
        d = os.path.join(base, stem, "subagents")
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.startswith("agent-") and f.endswith(".jsonl"):
                fp = os.path.join(d, f)
                rp = os.path.realpath(fp)
                if rp not in seen:
                    seen.add(rp)
                    res.append(fp)
    return sorted(res)


def _tool_rows(rec, reg, tmp, sid, ts, o, pending, owner=None):
    """Emit the Pre/PostToolUse rows of one transcript row; `owner` (a sub-agent id) is added as `agent_id` for sub-agent rows."""
    extra = {"agent_id": owner} if owner else {}
    c = (o.get("message") or {}).get("content")
    if o.get("type") == "assistant" and isinstance(c, list):
        for b in c:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                name, inp, tu = b.get("name"), b.get("input") or {}, b.get("id")
                if name in ("Agent", "Bash", "TaskStop", "SendMessage", "Workflow"):
                    pending[tu] = (name, inp)
                if name in ("Agent", "Bash"):
                    _emit(rec, reg, tmp, sid, ts, dict({"session_id": sid, "hook_event_name": "PreToolUse", "tool_name": name,
                                                        "tool_input": inp, "tool_use_id": tu}, **extra))
    elif o.get("type") == "user" and isinstance(c, list):
        for b in c:
            if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") in pending:
                name, inp = pending[b["tool_use_id"]]
                tur = o.get("toolUseResult")
                tr = tur if isinstance(tur, dict) else {"stdout": _text(b.get("content"))}
                _emit(rec, reg, tmp, sid, ts, dict({"session_id": sid, "hook_event_name": "PostToolUse", "tool_name": name,
                                                    "tool_input": inp, "tool_response": tr, "tool_use_id": b["tool_use_id"]}, **extra))


def _sub_rows(G, sub_files):
    """-> stable list of (ts, owner, row) over all sub-agent files (owner = row `agentId`, else the file name id), sorted by ts."""
    res = []
    for f in sub_files:
        fid = os.path.basename(f)[len("agent-"):-len(".jsonl")]
        ts = 0.0
        for _ln, _raw, o in _read_rows(G, f):
            ts = _ts(o, ts)
            res.append((ts, o.get("agentId") or fid, o))
    res.sort(key=lambda x: x[0])
    return res


def gate_outputs(orig, ts):
    """-> a `_task_outputs` stand-in keeping only output files last written at or before the replayed instant `ts`."""
    def gated():
        out = {}
        for tid, p in orig().items():
            try:
                if os.path.getmtime(p) <= ts:
                    out[tid] = p
            except OSError:
                pass
        return out
    return gated


def replay_file(G, rec, reg, path, tmp, sub_files=()):
    """-> (list of per-stop dicts {file, line_no, reg: {id: row}, inf: [(id, kind, source)], ts, by_bound: {bound: set(ids)}}, n sub-agent files used)."""
    rows = _read_rows(G, path)
    tl = {}
    for k, (_ln, raw, o) in enumerate(rows):
        G.tl_update(o, raw, k, tl)
    for tid, e in tl.items():
        if e["source"] == "inferred":
            e["first"] = next((k - 1 for k, r in enumerate(rows) if tid in r[1]), None)
    events, _bad = G.parse_file(path)
    by_idx = {}
    for e in events:
        if e.get("role") == "main":
            by_idx.setdefault(e["row_index"], []).append(e)
    sid = "shadow-" + os.path.splitext(os.path.basename(path))[0][:100]
    sid = "".join(c if c.isalnum() or c in "_.-" else "_" for c in sid)
    subs, si = _sub_rows(G, sub_files), 0
    pending, out, ts = {}, [], 0.0
    base_no_out = reg.NO_OUT_S
    orig_outputs = reg._task_outputs
    try:
        return _replay_loop(G, rec, reg, path, tmp, sub_files, rows, tl, by_idx, sid, subs, si, pending, out, ts, base_no_out, orig_outputs)
    finally:
        reg._task_outputs = orig_outputs


def _replay_loop(G, rec, reg, path, tmp, sub_files, rows, tl, by_idx, sid, subs, si, pending, out, ts, base_no_out, orig_outputs):
    for k, (ln, raw, o) in enumerate(rows):
        ts = _ts(o, ts)
        while si < len(subs) and subs[si][0] <= ts:      # sub-agent rows up to this main row: tool rows only, no stop events
            _tool_rows(rec, reg, tmp, sid, subs[si][0], subs[si][2], pending, subs[si][1])
            si += 1
        for e in by_idx.get(k, []):
            row = {"file": path, "line_no": e["line_no"], "ts": ts, "inf": G.live_at(tl, k, now=ts), "reg": {}}
            reg._task_outputs = gate_outputs(orig_outputs, ts)
            for bound in SENS:
                reg.NO_OUT_S = bound
                row["reg"][bound] = reg.main_live(tmp, sid, now=ts)
            reg.NO_OUT_S = base_no_out
            out.append(row)
        _tool_rows(rec, reg, tmp, sid, ts, o, pending)
        for tid, _st in G.notif_ids(o, raw):
            reg.append(tmp, sid, dict(_row(ts), ev="stop", kind="agent", id=tid, owner=None))
    return out, len(sub_files)


def _row(ts):
    return {"v": 1, "ts": round(ts, 3)}


def _emit(rec, reg, tmp, sid, ts, payload):
    try:
        for r in rec.rows_of(payload):
            r["ts"] = round(ts, 3)
            reg.append(tmp, sid, r)
    except Exception:
        pass


def flip_category(stop, ids):
    """Category of an inference-only stop (sub-agent shells): `real` when any id was launched in the main transcript (a recorder or
    oracle defect), else `subagent_owned` when any id is a shell seen only through a notification or a sub-agent report (a launch the main
    session cannot see; a documented, unmeasurable residual pending a separate adopt-stopped-owner change), else `unrecordable` (an agent id
    seen only by inference: a task_status attachment or a sub-agent listing, no hook event exists; a documented exclusion)."""
    info = {t[0]: (t[1], t[2]) for t in stop["inf"]}
    kinds = [info.get(i, ("?", "launch-row")) for i in ids]
    if any(src != "inferred" for _k, src in kinds):
        return "real"
    if any(k == "shell" for k, _src in kinds):
        return "subagent_owned"
    return "unrecordable"


def classify(stop, bound):
    inf_ids = {t[0] for t in stop["inf"]}
    reg_ids = set(stop["reg"][bound])
    return sorted(reg_ids - inf_ids), sorted(inf_ids - reg_ids)


def live_check(G, reg, runs, tdir, now=None):
    """Measurement A. `runs`: a runs dir or session ids. -> (counts {i, ii, iii}, n sessions with adopted shells, detail rows).
    Adopted shell = shell launch row whose owner (not None) has a stop row. (i) notification seen in the main transcript after the owner's
    stop; (ii) no notification and no shell stop row (wrong adoption); (iii) notification at or before the owner's stop, or the shell has
    its own stop row."""
    base = os.path.join(ROOT, ".laiath", "tmp", "i28live-%d" % os.getpid())
    items = []
    for r in runs:
        if os.path.isdir(r):
            items += [(f[:-6], os.path.join(r, f)) for f in sorted(os.listdir(r)) if f.endswith(".jsonl") and not f.endswith(".sub.jsonl")]
        else:
            items.append((r, os.path.join(reg.runs_dir(ROOT), r + ".jsonl")))
    counts, detail, n = {"i": 0, "ii": 0, "iii": 0}, [], 0
    for sid, rf in items:
        d = os.path.join(base, ".laiath", ".option-pipeline", "runs")
        os.makedirs(d, exist_ok=True)
        shutil.copyfile(rf, os.path.join(d, sid + ".jsonl"))
        sf = rf[:-6] + ".sub.jsonl"
        if os.path.isfile(sf):
            shutil.copyfile(sf, os.path.join(d, sid + ".sub.jsonl"))
        rs = reg.rows(base, sid, now=now if now is not None else 1e10)   # window check off: the replay is historical
        last, ostop = {}, {}
        for r in rs:
            last[r["id"]] = r
            if r["ev"] == "stop":
                ostop[r["id"]] = r["ts"]
        adopted = [r for i, r in last.items() if r["ev"] == "launch" and r.get("kind") == "shell" and r.get("owner") is not None
                   and r["owner"] in ostop]
        if not adopted:
            continue
        n += 1
        notif, tp, ts = {}, os.path.join(tdir, sid + ".jsonl"), 0.0
        if os.path.isfile(tp):
            for _ln, raw, o in _read_rows(G, tp):
                ts = _ts(o, ts)
                for tid, _st in G.notif_ids(o, raw):
                    notif.setdefault(tid, ts)
        for r in adopted:
            nt = notif.get(r["id"])
            if nt is not None and nt > ostop[r["owner"]]:
                k = "i"
            elif nt is None and not any(x["ev"] == "stop" and x["id"] == r["id"] for x in rs):
                k = "ii"
            else:
                k = "iii"
            counts[k] += 1
            detail.append("| %s | %s | %s | (%s) |" % (sid, r["id"], r["owner"], k))
    shutil.rmtree(base, ignore_errors=True)
    return counts, n, detail


def main(argv=None):
    global BASE_NO_OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", action="append", default=[], help="transcript directory (repeatable)")
    ap.add_argument("--transcript", action="append", default=[], help="main transcript file (repeatable)")
    ap.add_argument("--subagents-root", action="append", default=[], help="project dir holding <session>/subagents/ (repeatable)")
    ap.add_argument("--report", required=True)
    ap.add_argument("--adopt", action="store_true", help="main_live adopts shells of stopped sub-agent owners (default off)")
    ap.add_argument("--live-runs", nargs="+", default=[], help="runs dir or session ids for the live-session check")
    ap.add_argument("--transcripts", help="main transcript dir for --live-runs")
    a = ap.parse_args(argv)
    G = _load("gate_replay", os.path.join(HERE, "gate_replay.py"))
    sys.path.insert(0, HOOKS)
    reg = _load("_run_registry", os.path.join(HOOKS, "_run_registry.py"))
    BASE_NO_OUT = reg.NO_OUT_S
    rec = _load("run_registry_record", os.path.join(HOOKS, "run-registry-record.py"))
    reg.ADOPT = bool(a.adopt)
    # HOOK-CHANGE-TRIAGE 2026-12-10 verdict: HOOK-WRONG-NOT (replay artifact): with sub-agent rows merged the replay registry of one session reaches
    # 2.19 MB > CAP_BYTES (2 MiB), so `append` refuses later launch rows and `rows` drops old ones; the live hook keeps the cap (a real-session
    # gap is reported separately), the replay measures the recorder's rows, so it lifts the cap (for both the main and the sub file).
    reg.CAP_BYTES = 1 << 30
    os.makedirs(os.path.join(ROOT, ".laiath", "tmp"), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="i28shadow-", dir=os.path.join(ROOT, ".laiath", "tmp"))
    stops, sub_meta = [], []
    try:
        for p in G.find_files(a.transcript, a.dir):
            if "subagents" in p.split(os.sep):
                continue
            try:
                sf = find_subagent_files(p, a.subagents_root)
                got, n_sub = replay_file(G, rec, reg, p, tmp, sf)
                stops += got
                sub_meta.append((p, n_sub))
            except Exception as e:
                print("run_registry_shadow: skipped %s: %s: %s" % (p, type(e).__name__, e), file=sys.stderr)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    lines = ["# Shadow replay: run registry vs transcript inference", "",
             "NO_OUT_S shown in the disagreement rows: %d (the module default is the value under test)." % BASE_NO_OUT, "",
             "## Disagreements (NO_OUT_S=%d)" % BASE_NO_OUT, "",
             "| file | line | registry-only | inference-only | kind | age_s |", "|---|---|---|---|---|---|"]
    agree = reg_only = inf_only = 0
    cats = {"real": 0, "subagent_owned": 0, "unrecordable": 0}
    nonflip = 0
    for s in stops:
        ro, io = classify(s, BASE_NO_OUT)
        if not ro and not io:
            agree += 1
            continue
        if io:
            if s["reg"][BASE_NO_OUT]:
                nonflip += 1
            else:
                cats[flip_category(s, io)] += 1
        reg_only += bool(ro)
        inf_only += bool(io)
        live = s["reg"][BASE_NO_OUT]
        kinds = sorted({live[i].get("kind", "?") for i in ro} | {t[1] for t in s["inf"] if t[0] in io})
        ages = ["%d" % (s["ts"] - live[i]["ts"]) for i in ro]
        lines.append("| %s | %s | %s | %s | %s | %s |" % (s["file"], s["line_no"], ",".join(ro) or "-", ",".join(io) or "-",
                                                         "/".join(kinds) or "-", ",".join(ages) or "-"))
    n_files = sum(n for _p, n in sub_meta)
    missing = [p for p, n in sub_meta if n == 0]
    lines += ["", "## Summary", "", "stops compared: %d" % len(stops), "agree: %d" % agree,
              "registry-only (registry live, inference dead): %d" % reg_only, "inference-only (inference live, registry dead): %d" % inf_only,
              "", "## Inference-only flips (registry live set empty) by category", "",
              "flips_real: %d" % cats["real"],
              "flips_subagent_owned: %d" % cats["subagent_owned"],
              "held_to_released_strict: %d" % (cats["real"] + cats["subagent_owned"]) if a.adopt else None,
              "flips_unrecordable_excluded: %d" % cats["unrecordable"],
              "inference-only, registry non-empty (not a flip): %d" % nonflip, "",
              ("flips_subagent_owned: the shell was launched by a sub-agent (first seen in a report or notification in the main transcript); "
               "sub-agent transcripts were replayed for %d file(s) (owner = agent id), so a remaining row is a shard or agent whose sub-agent file is missing "
               "or a real gap; see the missing table." % n_files) if n_files else
              "flips_subagent_owned is an unmeasurable residual: the shell was launched by a sub-agent (first seen in a report or notification in the "
              "main transcript), and sub-agent transcripts are not replayed; it stays pending a separate adopt-stopped-owner change and is not relabelled.",
              "flips_unrecordable_excluded is a documented exclusion: agent ids seen only by inference (a task_status attachment, a sub-agent listing) have no hook event to record.",
              "", "## NO_OUT_S sensitivity", "", "| NO_OUT_S | agree | registry-only | inference-only | flipped vs %d |" % BASE_NO_OUT,
              "|---|---|---|---|---|"]
    for bound in SENS:
        ag = ro_n = io_n = flip = 0
        for s in stops:
            ro, io = classify(s, bound)
            ro0, io0 = classify(s, BASE_NO_OUT)
            ag += not ro and not io
            ro_n += bool(ro)
            io_n += bool(io)
            flip += (bool(ro) or bool(io)) != (bool(ro0) or bool(io0))
        lines.append("| %d | %d | %d | %d | %d |" % (bound, ag, ro_n, io_n, flip))
    lines += ["", "## Sub-agent transcripts", "", "subagent files replayed: %d" % n_files,
              "shards with no sub-agent files: %d" % len(missing), "", "| missing | main file |", "|---|---|"]
    lines += ["| missing | %s |" % p for p in missing]
    lines = [x for x in lines if x is not None]
    lines += ["", "adopt: %s" % ("on" if a.adopt else "off")] if a.adopt else []
    if a.live_runs:
        c, n, det = live_check(G, reg, a.live_runs, a.transcripts or "")
        lines += ["", "## Live-session check (adopted shells)", "", "sessions with adopted shells (n): %d" % n,
                  "(i) notification after owner stop: %d" % c["i"], "(ii) no notification, no stop row: %d" % c["ii"],
                  "(iii) notification before owner stop or own stop row: %d" % c["iii"]]
        if n < 5:
            lines.append("insufficient n (below 5): not a pass")
        lines += ["", "| session | shell | owner | class |", "|---|---|---|---|"] + det
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
