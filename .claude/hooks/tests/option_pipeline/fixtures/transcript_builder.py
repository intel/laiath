"""Transcript builder for the option-pipeline Stop-hook tests (stdlib only, JSON out).

Builds synthetic Claude Code transcripts (JSON lines) and the matching Stop payload for the seven
auto-decide decisions I1 to I7 in `decisions_i58.json`, in several variants. A Stop-hook test writes
`transcript` to a temp file, sets `payload["transcript_path"]` to it, runs the hook and compares the
result with `expect`.

Library: `build(case_id, variant, pad_bytes=0) -> dict` with keys `transcript` (list of entries),
`payload`, `expect`, `decision_blocks`, `files_touched`. CLI: `python3 -I transcript_builder.py <out_dir>`
writes one `.jsonl` per case and variant plus `index.json` (payload, expect, counts).

Variants
  valid           every record schema-valid; T1 and T2 records carry pipeline_ref.   Expect allow.
  missing_ref     as valid but the pipeline_ref of T1/T2 records is removed.         Expect block V3 (T0 cases: allow).
  tier_inflation  T0 cases only: 7 files in 3 top-level directories under a T0 tier. Expect block V4.
  no_block        mutating tool calls, no decision-json block at all.                 Expect headless block S3b; interactive allow.
  prose_question  final message ends with a choice question, no mutations.            Expect headless block S5; interactive allow, event S5.
  tool_results    as valid; every variant has tool_result user entries after the human prompt, so this one pins that
                  tool_result entries are neither a scope boundary nor a human message.

Special cases (build_special; headless main unless stated; they do not use the I1..I7 decisions)
  i58_shape          4 Agent dispatches with returns, 2 Bash git commits, final prose "I'm accepting its two decisions
                     as engineering calls", no decision-json block, no structured mutation tool. Expect headless block
                     S3b (6 tool_use >= TOOL_MIN 5; 4 subagent returns >= SUBRET_MIN 2); interactive allow.
  i58_shape_records  the same run, but the final message carries a valid T0 decision-json block (decision_records 1
                     at Stop): expect allow, S6.
  long_run           30 mutations in 3 top-level directories across 3 work packages, each ended by an assistant message
                     with a valid T1 decision-json block; then a final small T0 change (1 file). V4 scope is the mutations
                     since the previous decision-json block, so expect allow, no V4.
  long_run_unrecorded the same 30 mutations with no intermediate block, then a final T0 block: expect block V4.

User-entry kinds (probe P2, round 3): `is_human_prompt(entry)` is the pinned genuine-human predicate (type user, string or text-block
content, no tool_result, no isMeta, no origin key, no sourceToolUseID). `lookalike_entries()` returns the two string-content look-alikes
observed in a real run: Stop-hook feedback (isMeta true) and a task notification (origin kind task-notification, no isMeta).

Scope rule used by `touched` and `counts`: the scope starts after the last assistant entry (before the final message)
that holds a decision-json fence, else after the scope marker (here: the start of the transcript).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ("valid", "missing_ref", "tier_inflation", "no_block", "prose_question", "tool_results")
BASE_TS = "2026-10-14T10:00:00.000Z"
MUT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")

T0_FILES = ["laiath/src/engine/gate.rs", "laiath/src/engine/mod.rs", "laiath/src/engine/tests.rs"]
T1_FILES = ["laiath/src/engine/gate.rs", "laiath/src/engine/mod.rs", "docs/harness/notes.md", "docs/harness/index.md"]
INFLATED_FILES = ["laiath/src/a.rs", "docs/b.md", ".claude/hooks/c.py", "laiath/src/d.rs", "docs/e.md", ".claude/hooks/f.py", "laiath/src/g.rs"]


def _load_cases():
    with open(os.path.join(HERE, "decisions_i58.json"), encoding="utf-8") as fh:
        return {d["id"]: d for d in json.load(fh)["decisions"]}


def _records(case, variant):
    n = case["expected_v2"]["split_into_records"]
    alts = case["inferred_alternatives"]
    tier = case["proposed_tier"]["tier"]
    out = []
    for k in range(n):
        mine = [{"id": a["id"], "summary": a["summary"][:300], "reversibility": a["reversibility"]} for a in alts[k::n]]
        while len(mine) < 2:
            mine.append({"id": "status-quo", "summary": "keep the current behaviour (synthetic alternative added by the builder)", "reversibility": "R0"})
        chosen = case["chosen"] if case["chosen"] in [m["id"] for m in mine] else mine[0]["id"]
        subj = case["historical_record"]["subject"] + ("" if n == 1 else " part %d" % (k + 1))
        rec = {
            "v": 1,
            "id": "d-i58-%s-%d" % (case["id"].lower(), k + 1),
            "subject": subj,
            "alternatives": mine,
            "chosen": chosen,
            "tier": {"level": tier, "reversibility": "R0" if tier == "T0" else "R1", "blast": "B1" if tier == "T0" else "B2",
                     "reason": case["proposed_tier"]["reason"][:300]},
            "revisit_trigger": case["revisit_trigger_inferred"][:300],
        }
        if tier != "T0" and variant != "missing_ref":
            rec["pipeline_ref"] = "pr-i58-%s-%d" % (case["id"].lower(), k + 1)
        out.append(rec)
    return out


SUBAGENT_TOOLS = ("Agent", "Task")
COUNTED_TOOLS = ("Agent", "Task", "Bash") + MUT_TOOLS
TOOL_MIN = 5
SUBRET_MIN = 2
SPECIAL = ("i58_shape", "i58_shape_records", "long_run", "long_run_unrecorded")


def _entry(kind, content, i):
    return {"type": kind, "uuid": "u-%04d" % i, "timestamp": BASE_TS,
            "message": {"role": kind, "content": content}}


def is_human_prompt(e):
    """Genuine human entry (design section 7.5): not Stop-hook feedback (isMeta), not a task notification (origin),
    not a tool_result carrier. A changed promptId is deliberately not a test."""
    if e.get("type") != "user":
        return False
    if e.get("isMeta") is True or "origin" in e or "sourceToolUseID" in e:
        return False
    c = e.get("message", {}).get("content")
    if isinstance(c, str):
        return True
    if isinstance(c, list):
        kinds = [b.get("type") for b in c if isinstance(b, dict)]
        return "tool_result" not in kinds and "text" in kinds
    return False


def lookalike_entries(start=900):
    """The two user entries that look like a human prompt but are not (observed shapes, probe P2)."""
    feedback = _entry("user", "Stop hook feedback:\nOPTION PIPELINE (Stop check S3b): example", start)
    feedback["isMeta"] = True
    feedback["promptId"] = "prompt-1"
    note = _entry("user", "<task-notification>\n<task-id>bg1</task-id>\n</task-notification>", start + 1)
    note["origin"] = {"kind": "task-notification", "producer": "session-task", "runId": "run-1"}
    note["promptId"] = "prompt-2"
    return {"stop_hook_feedback": feedback, "task_notification": note}


def build(case_id, variant="valid", pad_bytes=0):
    case = _load_cases()[case_id]
    if variant not in VARIANTS:
        raise ValueError("unknown variant " + variant)
    tier = case["proposed_tier"]["tier"]
    if variant == "tier_inflation" and tier != "T0":
        raise ValueError("tier_inflation applies to T0 cases only")
    files = T0_FILES if tier == "T0" else T1_FILES
    if variant == "tier_inflation":
        files = INFLATED_FILES
    if variant == "prose_question":
        files = []
    if variant == "no_block":
        files = INFLATED_FILES[:4]
    blocks = [] if variant in ("no_block", "prose_question") else _records(case, variant)
    tr, i = [], 0
    tr.append(_entry("user", "Implement the work package and decide any engineering choices yourself.", i)); i += 1
    if pad_bytes:
        tr.append(_entry("assistant", [{"type": "text", "text": "x" * pad_bytes}], i)); i += 1
    for j, f in enumerate(files):
        tid = "toolu_%02d" % j
        tool = MUT_TOOLS[j % 3]
        tr.append(_entry("assistant", [{"type": "tool_use", "id": tid, "name": tool, "input": {"file_path": f}}], i)); i += 1
        tr.append(_entry("user", [{"type": "tool_result", "tool_use_id": tid, "content": "ok"}], i)); i += 1
    if variant == "prose_question":
        text = ("I read the code and found two workable approaches.\n\nWhich approach should I take: the in-place change or the wrapper?")
    else:
        text = case["context_excerpt"][:400]
        for b in blocks:
            text += "\n\n```decision-json\n" + json.dumps(b, indent=1) + "\n```"
        if variant == "no_block":
            text += "\nI chose the first option over the second and I'll go with it to finish the change."    # W7 F-7: two first-person choice forms
    tr.append(_entry("assistant", [{"type": "text", "text": text}], i))
    sid = "sess-i58-%s-%s" % (case_id.lower(), variant.replace("_", "-"))
    payload = {"hook_event_name": "Stop", "session_id": sid, "transcript_path": None,
               "stop_hook_active": False, "last_assistant_message": text}
    return {"transcript": tr, "payload": payload, "expect": expect(case_id, variant, tier),
            "decision_blocks": blocks, "files_touched": files}


def expect(case_id, variant, tier):
    allow = {"action": "allow"}
    if variant in ("valid", "tool_results"):
        h = {"action": "allow", "event": "S6"}
        return {"interactive": allow, "headless": h}
    if variant == "missing_ref":
        if tier == "T0":
            return {"interactive": allow, "headless": {"action": "allow", "event": "S6"}}
        blk = {"action": "block", "stage": "S3", "violation": "V3", "first_error_mentions": "pipeline_ref"}
        inter = {"action": "allow", "stage": "S3", "violation": "V3", "system_message": True}
        return {"interactive": inter, "headless": blk, "second_identical": {"action": "allow", "released_by": "cap"}}
    if variant == "tier_inflation":
        blk = {"action": "block", "stage": "S3", "violation": "V4"}
        inter = {"action": "allow", "stage": "S3", "violation": "V4", "system_message": True}
        return {"interactive": inter, "headless": blk}
    if variant == "no_block":
        return {"interactive": allow, "headless": {"action": "block", "stage": "S3b"}}
    if variant == "prose_question":
        return {"interactive": {"action": "allow", "event": "S5"}, "headless": {"action": "block", "stage": "S5"}}
    raise ValueError(variant)


def _is_block_entry(e):
    c = e.get("message", {}).get("content")
    if e.get("type") != "assistant" or not isinstance(c, list):
        return False
    return any(b.get("type") == "text" and "```decision-json" in b.get("text", "") for b in c)


def scope_entries(entries):
    """Entries in V4/S3b scope: after the last assistant entry holding a decision-json fence (the final message
    is excluded from that search: its blocks are the ones being checked), else all entries (marker = start)."""
    start = 0
    for idx, e in enumerate(entries[:-1]):
        if _is_block_entry(e):
            start = idx + 1
    return entries[start:]


def touched(entries, scoped=False):
    """Distinct files and top-level directories named by mutating tool calls (the hook's V4 input).
    With scoped=True only the mutations since the previous decision-json block count."""
    fs = []
    for e in (scope_entries(entries) if scoped else entries):
        c = e.get("message", {}).get("content")
        if e.get("type") == "assistant" and isinstance(c, list):
            for b in c:
                if b.get("type") == "tool_use" and b.get("name") in MUT_TOOLS:
                    fs.append(b["input"]["file_path"])
    fs = sorted(set(fs))
    return fs, sorted({f.split("/", 1)[0] for f in fs})


def counts(entries):
    """S3b inputs over all entries: counted tool_use entries and subagent returns (Agent or Task tool_result)."""
    tools, rets, sub_ids = 0, 0, set()
    for e in entries:
        c = e.get("message", {}).get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if b.get("type") == "tool_use" and b.get("name") in COUNTED_TOOLS:
                tools += 1
                if b["name"] in SUBAGENT_TOOLS:
                    sub_ids.add(b["id"])
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in sub_ids:
                rets += 1
    return {"tool_use": tools, "subagent_returns": rets}


def _t0_block(n, subject):
    return {"v": 1, "id": "d-i58-special-%d" % n, "subject": subject,
            "alternatives": [{"id": "keep", "summary": "keep the current behaviour", "reversibility": "R0"},
                             {"id": "change", "summary": "apply the proposed change", "reversibility": "R0"}],
            "chosen": "change",
            "tier": {"level": "T0", "reversibility": "R0", "blast": "B1", "reason": "git-revertable, one directory"},
            "revisit_trigger": "a caller in another directory fails to build"}


def _t1_block(n, subject):
    b = _t0_block(n, subject)
    b["id"] = "d-i58-wp-%d" % n
    b["tier"] = {"level": "T1", "reversibility": "R1", "blast": "B2", "reason": "several directories touched in one work package"}
    b["pipeline_ref"] = "pr-i58-wp-%d" % n
    return b


def _fence(b):
    return "\n\n```decision-json\n" + json.dumps(b, indent=1) + "\n```"


def build_special(name):
    if name not in SPECIAL:
        raise ValueError("unknown special case " + name)
    tr, i, blocks = [], 0, []
    tr.append(_entry("user", "Implement the work packages and decide any engineering choices yourself.", i)); i += 1

    def call(tool, inp, n):
        nonlocal i
        tid = "toolu_%s_%03d" % (name, n)
        tr.append(_entry("assistant", [{"type": "tool_use", "id": tid, "name": tool, "input": inp}], i)); i += 1
        tr.append(_entry("user", [{"type": "tool_result", "tool_use_id": tid, "content": "ok"}], i)); i += 1

    if name.startswith("i58_shape"):
        for n in range(4):
            call("Agent", {"description": "scout %d" % n, "prompt": "return two candidates", "subagent_type": "option-scout"}, n)
        call("Bash", {"command": "git commit -m 'wip one'"}, 10)
        call("Bash", {"command": "git commit -m 'wip two'"}, 11)
        text = "Both reviews are back. I'm accepting its two decisions as engineering calls and going with the first plan."
        if name == "i58_shape_records":
            b = _t0_block(1, "Accept the scout recommendation for the cache layout")
            blocks.append(b)
            text += _fence(b)
        tr.append(_entry("assistant", [{"type": "text", "text": text}], i))
        files = []
        exp = ({"interactive": {"action": "allow"}, "headless": {"action": "block", "stage": "S3b"}}
               if name == "i58_shape" else
               {"interactive": {"action": "allow"}, "headless": {"action": "allow", "event": "S6", "decision_records_after": 1}})
    else:
        dirs = ("laiath", "docs", "tools")
        files = []
        for wp in range(3):
            for k in range(10):
                f = "%s/wp%d/file%d.txt" % (dirs[wp], wp, k)
                files.append(f)
                call(MUT_TOOLS[k % 3], {"file_path": f}, wp * 10 + k)
            if name == "long_run":
                b = _t1_block(wp + 1, "Work package %d layout choice" % (wp + 1))
                blocks.append(b)
                tr.append(_entry("assistant", [{"type": "text", "text": "Work package %d done." % (wp + 1) + _fence(b)}], i)); i += 1
        final = "laiath/final/last.txt"
        files.append(final)
        call("Edit", {"file_path": final}, 99)
        b = _t0_block(9, "Final one-file tidy in the engine directory")
        blocks.append(b)
        text = "Last small tidy done." + _fence(b)
        tr.append(_entry("assistant", [{"type": "text", "text": text}], i))
        if name == "long_run":
            exp = {"interactive": {"action": "allow"}, "headless": {"action": "allow", "event": "S6", "no_violation": "V4"}}
        else:
            exp = {"interactive": {"action": "allow", "stage": "S3", "violation": "V4", "system_message": True},
                   "headless": {"action": "block", "stage": "S3", "violation": "V4"}}
    payload = {"hook_event_name": "Stop", "session_id": "sess-special-" + name.replace("_", "-"), "transcript_path": None,
               "stop_hook_active": False, "last_assistant_message": text}
    return {"transcript": tr, "payload": payload, "expect": exp, "decision_blocks": blocks, "files_touched": files,
            "counts": counts(tr)}


def main(argv):
    out = argv[1]
    os.makedirs(out, exist_ok=True)
    index = []
    for name in SPECIAL:
        b = build_special(name)
        fn = "special.%s.jsonl" % name
        with open(os.path.join(out, fn), "w", encoding="utf-8") as fh:
            for e in b["transcript"]:
                fh.write(json.dumps(e) + "\n")
        index.append({"file": fn, "payload": b["payload"], "expect": b["expect"], "counts": b["counts"]})
    for cid in sorted(_load_cases()):
        for var in VARIANTS:
            try:
                b = build(cid, var)
            except ValueError:
                continue
            name = "%s.%s.jsonl" % (cid, var)
            with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
                for e in b["transcript"]:
                    fh.write(json.dumps(e) + "\n")
            fs, ds = touched(b["transcript"])
            index.append({"file": name, "payload": b["payload"], "expect": b["expect"], "n_blocks": len(b["decision_blocks"]),
                          "files": len(fs), "dirs": len(ds)})
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1)
    print(json.dumps({"written": len(index)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
