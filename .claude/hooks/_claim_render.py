# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Claim dossier renderings (claim-audit plan section 6.1). Pure functions over `_claim_fold.Fold.dossier()` output.

DOWNSTREAM: for downstream agents and the dispatcher: the latest entry, the PASS record, then every earlier
revision newest first with evidence, outcome, findings and the amendment reason (the pitfalls and learnings).
REVIEWER: for the round of a later revision: earlier revisions' text, evidence, findings and amendment reasons,
never verdict labels, outcomes or PASS data. Size caps come from claim_schema.json; every omission is counted and
named. Stdlib only.
"""
import re

import _claim_schema as S

MARK = S.const("render_cut_mark")                   # the render-affecting constants live in the schema file, under the
MAX_EVIDENCE = S.const("evidence_max_items")        # `constants_version` pin (round 12, B8); per revision block, the rest
MAX_FINDINGS = S.const("render_max_findings")       # is counted and named


def _s(x):
    """`str(x)` that cannot raise: a forged field (an int of 5000 digits, a recursive list) reads as empty text (S7 totality sweep: a dossier of a
    hostile ledger reaches the supplement)."""
    try:
        return str(x)
    except (ValueError, RecursionError, MemoryError):
        return ""


def _clip(text, n):
    """One line: whitespace (newlines included) is collapsed, then clipped to `n` characters with the cut marked. Every
    free-text field of a rendering goes through here, so a line of author or reviewer text can never start a line of
    its own (a prefixed one-line field cannot form a `--- claim ... ---` delimiter)."""
    text = " ".join(_s(text or "").split())
    return text if len(text) <= n else text[: max(0, n - len(MARK))] + MARK


def _finding_line(f, n):
    fid = f"{f['id']} " if f.get("id") else ""
    return _clip(f"{fid}[{f.get('scope', '?')}/{f.get('impact', '?')}/{f.get('cost', '?')}] {f.get('detail', '')}", n)


def _caps():
    return (S.const("supplement_max_chars"), S.const("supplement_text_max_chars"), S.const("supplement_item_max_chars"))


def _revision_block(r, audience, text_cap, item_cap):
    lines = [f"revision {r['rev']}" + (f" (outcome {r['outcome']})" if audience == "downstream" else ""),
             "claim: " + _clip(r["text"], text_cap)]
    ev = r.get("evidence") or []
    for e in ev[:MAX_EVIDENCE]:
        lines.append("evidence: " + _clip(e, item_cap))
    if len(ev) > MAX_EVIDENCE:
        lines.append(f"{len(ev) - MAX_EVIDENCE} more evidence item(s) omitted, see ledger")
    if audience == "downstream" and r.get("verdicts"):
        lines.append("verdicts: " + ", ".join(r["verdicts"]))
    fs = r.get("findings") or []
    for f in fs[:MAX_FINDINGS]:
        lines.append("finding: " + _finding_line(f, item_cap))
    if len(fs) > MAX_FINDINGS:
        lines.append(f"{len(fs) - MAX_FINDINGS} more finding(s) omitted, see ledger")
    if r.get("reason"):
        lbl = "supersedes reason: " if (audience == "downstream" and r.get("rev") == 1 and not r.get("amendment")) else "amendment reason: "
        lines.append(lbl + _clip(r["reason"], item_cap))
    if audience == "downstream":
        am = r.get("amendment")
        raw_addrs = S.as_list(am.get("addresses") if isinstance(am, dict) else r.get("addresses"))
        addrs = [_s(a) for a in raw_addrs if _s(a).strip()]
        if addrs:
            lines.append("amendment addresses: " + _clip(", ".join(addrs), item_cap))
    return "\n".join(lines)


def render(dossier, audience, ledger_hint="the claim ledger", cap=None, include_current=True):
    """`cap` overrides the total size cap; `include_current=False` (reviewer audience only) leaves the current revision
    out: `reviewer_block` prints it itself and the history is the earlier revisions only."""
    return render_counted(dossier, audience, ledger_hint, cap, include_current)[0]


def render_counted(dossier, audience, ledger_hint="the claim ledger", cap=None, include_current=True):
    """`(text, omitted, hard)`: the rendering of `render`, the number of earlier revisions it names as omitted (a structured count, never
    read back from the text) and whether the hard cap cut the middle of it. S7's `supplement_block` counts both as omissions."""
    if audience not in ("downstream", "reviewer"):
        raise ValueError("audience")
    cap_default, text_cap, item_cap = _caps()
    cap = cap_default if cap is None else cap
    v = S.schema()["versions"]["render_version"]
    cid, revs = _clip(_s(dossier["claim_id"]), 80), dossier["revisions"]
    stamp = f"render_version {v}"
    if audience == "downstream":                          # a reviewer prompt is rebuilt by the launch check and the
        dv = dossier["dossier_version"]                   # recorder: only `render_version` may change its text
        stamp += f", dossier_version {dv}"
    head = [f"CLAIM {cid} ({stamp})", f"current revision: {dossier['revision_current']}"]
    if audience == "downstream":
        meta = revs[-1].get("metadata") if revs and isinstance(revs[-1], dict) else None
        decl = dossier.get("declared")
        raw_kind = (meta.get("claim_kind") if isinstance(meta, dict) else None) or (decl.get("claim_kind") if isinstance(decl, dict) else None) or "other"
        head.append(f"state: {dossier['state']}; kind: {_clip(_s(raw_kind), 80)}; critical: {dossier['critical']}; "
                    f"irreversible_downstream: {dossier['irreversible_downstream']}; floor: {dossier['sev_floor']}")
        p = dossier.get("pass")
        if p:
            head.append(f"PASS at revision {p['revision']} (round {p['round']}, at {p['at']})")
            for c in p["confirmers"]:
                head.append("confirmer " + _s(c["seat"]) + ": " + _clip(c.get("reason", ""), item_cap))
        lin = dossier.get("lineage") or {}
        if lin.get("supersedes") or lin.get("ext_ref"):
            head.append("corrects an earlier PASS: " + _s(lin.get("supersedes") or lin.get("ext_ref")))
        if dossier.get("pass_superseded_by"):
            head.append("PASS superseded by claim " + _s(dossier["pass_superseded_by"]))
    else:
        head.append("Only the current revision is the subject of this review. Earlier revisions follow with "
                    "their findings so they are not repeated; they carry no verdict.")
    cur, earlier = revs[-1], list(reversed(revs[:-1]))
    body = ["--- latest ---", _revision_block(cur, audience, text_cap, item_cap)] if audience == "downstream" \
        else ["--- current revision ---", _revision_block({**cur, "outcome": ""}, audience, text_cap, item_cap)] \
        if include_current else []
    tail = [f"ledger: {ledger_hint}, claim {cid}"]
    used = sum(len(x) + 1 for x in head + body + tail)
    kept, omitted = [], 0
    for r in earlier:                                     # newest first, budget by characters
        blk = _revision_block(r, audience, text_cap, item_cap)
        if used + len(blk) + 20 > cap:
            omitted = len(earlier) - len(kept)            # keep a newest-first prefix; the rest is named, not guessed
            break
        kept.append(blk)
        used += len(blk) + 1
    mid = ["--- earlier revisions, newest first ---"] + kept if kept else []
    if omitted:
        mid.append(f"{omitted} earlier revision(s) omitted, see ledger")
    out = "\n".join(head + body + mid + tail)
    if len(out) > cap:                                    # hard cap: head and tail kept, the middle cut, the omission named
        core = "\n".join(head + body + (["--- earlier revisions, newest first ---"] + kept if kept else []))
        survivors = len(kept)
        for _ in range(3):                                # the omission line takes room: settle on the survivor count
            gone = len(earlier) - survivors
            tailtxt = (f"{gone} earlier revision(s) omitted, see ledger\n" if gone else "") + tail[0]
            cut = core[: max(0, cap - len(tailtxt) - len(MARK) - 2)]
            now = sum(1 for b in kept if b in cut)
            if now == survivors:
                break
            survivors = now
        out = cut + MARK + "\n" + tailtxt
        return out, gone, True
    return out, omitted, False


# ---- reviewer prompt: the one producer and the launch check (plan 5.2, R55) --------------------------------
BLOCK_CAP = S.const("reviewer_block_max_chars")      # plan 6.1: the whole reviewer block, history included (schema constant)


def reviewer_block(dossier):
    """The claim block of a reviewer prompt for the dossier's CURRENT revision: one-line claim, the evidence list and,
    above revision 1, the history rendering (earlier revisions only). This is the only producer: the hook puts its text
    into the registration deny message and builds the launch comparison from it. Every free-text field is one
    collapsed, clipped line (claim 1200, evidence item 400 characters, at most 8 items, the rest counted) and the
    whole block is hard-capped at 6000 characters, so it always parses under `parse_reviewer_header` and its size is
    bounded whatever the author or a reviewer wrote."""
    cur = dossier["revisions"][-1]
    _cap, text_cap, item_cap = _caps()
    lines = [f"--- claim {dossier['claim_id']} revision {dossier['revision_current']} ---",
             "claim: " + _clip(cur["text"], text_cap), "evidence:"]
    ev = cur.get("evidence") or []
    lines += ["- " + _clip(e, item_cap) for e in ev[:MAX_EVIDENCE]]
    if len(ev) > MAX_EVIDENCE:
        lines.append(f"{len(ev) - MAX_EVIDENCE} more evidence item(s) omitted, see ledger")
    out = "\n".join(lines)
    if dossier["revision_current"] > 1:
        out += "\nhistory:\n" + render(dossier, "reviewer", cap=max(0, BLOCK_CAP - len(out) - 10), include_current=False)
    return out if len(out) <= BLOCK_CAP else out[: BLOCK_CAP - len(MARK)] + MARK


BLOCK_FILE_MAX_BYTES = 65536          # a block is capped at BLOCK_CAP characters; this bounds the read of a planted file
_BLOCK_ID = re.compile(r"^c\d{1,9}$")


def write_block_files(root, session, blocks):
    """Write each `{claim_id: block text}` of `blocks` to `<root>/<blocks_dir_rel(session)>/<claim_id>.txt` (whole-file replace), the files the
    id-only dispatch prompt names in its `CLAIM-BLOCKS:` line. The hook shells call it after their ledger append, with the blocks the decision
    rendered from the rows it wrote, so a file always holds the block of the claim's current revision. An id that is not `c<number>` is skipped."""
    import os
    import _safe_io as IO
    d = os.path.join(root, S.blocks_dir_rel(session))
    os.makedirs(d, exist_ok=True)
    for cid, text in blocks.items():
        if isinstance(cid, str) and _BLOCK_ID.match(cid) and isinstance(text, str):
            IO.replace_text(os.path.join(d, cid + ".txt"), text)
    prune_block_dirs(root, session)


BLOCK_DIR_MAX_AGE_S = 7 * 86400       # a session's block directory untouched this long belongs to a finished session


def prune_block_dirs(root, keep_session, now=None, max_age_s=BLOCK_DIR_MAX_AGE_S):
    """Remove the block directories of other sessions whose newest file (or the directory itself) was last modified more than `max_age_s`
    ago, so `<ledger dir>/blocks/` does not grow by one directory per session for ever. The directory of `keep_session` and any symlink are
    never touched. Total: every error is ignored and nothing is raised. Returns the names removed."""
    import os
    import shutil
    import time
    gone = []
    try:
        base = os.path.join(root, S.BLOCKS_DIR)
        keep = os.path.basename(S.blocks_dir_rel(keep_session))
        now = time.time() if now is None else now
        for name in os.listdir(base):
            p = os.path.join(base, name)
            if name == keep or os.path.islink(p) or not os.path.isdir(p):
                continue
            try:
                newest = max([os.path.getmtime(p)] + [os.path.getmtime(os.path.join(p, f)) for f in os.listdir(p)])
                if now - newest > max_age_s:
                    shutil.rmtree(p)
                    gone.append(name)
            except OSError:
                continue
    except Exception:
        pass
    return gone


def block_file_text(root, session, cid):
    """The text of the block file of `cid`, or None when it is missing, not a regular file, too large or unreadable."""
    import os
    import _safe_io as IO
    if not (isinstance(cid, str) and _BLOCK_ID.match(cid)):
        return None
    try:
        return IO.read_text(os.path.join(root, S.blocks_dir_rel(session), cid + ".txt"), BLOCK_FILE_MAX_BYTES)
    except Exception:
        return None


def reviewer_prompt(dossiers, rnd):
    """The whole prompt a `claim-reviewer` launch must carry: header then the blocks, nothing else."""
    ids = ",".join(_s(d["claim_id"]) for d in dossiers)
    return "\n\n".join([f"claim_ids: {ids}\nround: {rnd}"] + [reviewer_block(d) for d in dossiers])


_PLACEHOLDER = re.compile(r"<(?:[^<>]|<[^<>]*>)*>")


def template_problems(template=None):
    """Differences between the schema `text["header-format"]` template (the text the generator writes into the agent
    files and an LLM reproduces) and the prompt `reviewer_prompt` builds, as a list of strings, empty when they agree.
    Each template line becomes a pattern (a `<...>` placeholder is any text, `,...` marks a list); the last line is the
    item line every further prompt line must match. `gen_claim_text.py` refuses to write or `--check` while this fails,
    so the template cannot drift from the builder (round 12, B6)."""
    tpl = list(S.schema()["text"]["header-format"] if template is None else template)
    pats = [re.compile("^" + ".+".join(re.escape(x) for x in _PLACEHOLDER.split(ln.replace(",...", ""))) + "$")
            for ln in tpl]
    docs = [{"claim_id": cid, "revision_current": 1, "dossier_version": 0,
             "revisions": [{"rev": 1, "text": "claim text", "evidence": ["ev-a", "cmd:ev-b"]}]} for cid in ("c1", "c2")]
    head, first = reviewer_prompt(docs, 1).split("\n\n")[:2]
    got = head.split("\n") + [""] + first.split("\n")
    if len(tpl) < 2 or len(got) < len(tpl) - 1:
        return ["the template has fewer than 2 lines or the prompt fewer lines than the template"]
    problems = [f"template line {i + 1} {tpl[i]!r} does not match the prompt line {got[i]!r}"
                for i, p in enumerate(pats[:-1]) if not p.match(got[i])]
    problems += [f"prompt line {ln!r} does not match the template item line {tpl[-1]!r}"
                 for ln in got[len(pats) - 1:] if not pats[-1].match(ln)]
    return problems


def _norm_prompt(p):
    return "\n".join(ln.rstrip() for ln in _s(p or "").replace("\r\n", "\n").replace("\r", "\n").strip().split("\n"))


norm_prompt = _norm_prompt        # the one comparison form of a prompt and of the S7 supplement block (line endings, trailing spaces)


# ---- downstream supplement: the `VERIFIED CLAIMS` block of the positive gate (slice S7, plan 4.2 row 6, 6.1) -----------------
SUPPLEMENT_HEAD = "VERIFIED CLAIMS (render_version {v}, built from the ledger by the claim-audit hook, not by the author)"
SUPPLEMENT_END = "END VERIFIED CLAIMS"
SUPPLEMENT_MIN_CLAIM_CHARS = 400      # a claim that would get less room than this is omitted and counted, never squeezed to a stump
SUPPLEMENT_RESERVE = 80               # room kept for the one `N claim(s) omitted` line


def supplement_block(dossiers, not_verified=()):
    """`(text, cut)` of the `VERIFIED CLAIMS` block a guarded downstream dispatch receives: the head line, the downstream rendering of each
    standing dossier, one `NOT VERIFIED: <id> (<reason>)` line per `(id, reason)` of `not_verified` (at most `batch_cap`), the omission line when a
    claim had no room, and the end line. The whole text is hard-capped at the schema `supplement_max_chars`: each claim is rendered with its
    share of what the fixed lines leave (the budget is divided among the claims not yet rendered), so the sum cannot pass the cap, a claim with
    less than `SUPPLEMENT_MIN_CLAIM_CHARS` of room is omitted with the rest and named, and `cut` counts every omission as a structured number:
    claims left out, earlier revisions the renderings name as omitted, renderings whose middle the hard cap cut, `not_verified` lines past
    the batch cap. Every free-text field is one clipped line (`_clip`), so author text can never start a line of the block's own. Total over
    any dossier list the fold produces; pure."""
    cap = S.const("supplement_max_chars")
    head = SUPPLEMENT_HEAD.format(v=S.schema()["versions"]["render_version"])
    nv_all = [(i, w) for i, w in not_verified]
    nv_max = S.const("batch_cap")
    nv = ["NOT VERIFIED: " + _clip(i, 80) + " (" + _clip(w, 120) + ")" for i, w in nv_all[:nv_max]]
    cut = max(0, len(nv_all) - nv_max)
    fixed = len(head) + 1 + sum(len(x) + 1 for x in nv) + len(SUPPLEMENT_END) + SUPPLEMENT_RESERVE
    remaining, parts, left = max(0, cap - fixed), [], list(dossiers)
    omitted_claims = 0
    for i, d in enumerate(left):
        share = remaining // (len(left) - i)
        if share < SUPPLEMENT_MIN_CLAIM_CHARS:
            omitted_claims = len(left) - i
            break
        text, omitted, hard = render_counted(d, "downstream", cap=share)
        if len(text) + 1 > remaining:
            omitted_claims = len(left) - i
            break
        parts.append(text)
        remaining -= len(text) + 1
        cut += omitted + (1 if hard else 0)
    cut += omitted_claims
    lines = [head] + parts + nv + ([f"{omitted_claims} claim(s) omitted, see ledger"] if omitted_claims else []) + [SUPPLEMENT_END]
    out = "\n".join(lines)
    if len(out) > cap:                                    # not reachable with the budget above; a bound that holds whatever is rendered
        out = out[: max(0, cap - len(SUPPLEMENT_END) - len(MARK) - 1)] + MARK + "\n" + SUPPLEMENT_END
        cut += 1
    return out, cut


_NUM = r"\d{1,9}"        # a bounded digit run: int() of a longer run raises ValueError (R21-A-1), so a longer one is no header
_HDR = re.compile(r"\Aclaim_ids: ([^\n]+)\nround: (" + _NUM + r")\n")
_BLK = re.compile(r"^--- claim (\S+) revision (" + _NUM + r") ---$", re.M)


def parse_reviewer_header(prompt):
    """(ids, round, {id: revision}) from a reviewer prompt, or None when the header or a block line is malformed or names
    more than `batch_cap` ids (a batch holds at most that many claims, so a longer id list is no header; it also bounds
    the rows one launch can write, R1-T4)."""
    p = _norm_prompt(prompt)
    m = _HDR.match(p)
    if not m:
        return None
    ids = [x.strip() for x in m.group(1).split(",") if x.strip()]
    revs = {cid: int(rev) for cid, rev in _BLK.findall(p)}
    if not ids or len(ids) > S.const("batch_cap") or len(set(ids)) != len(ids) or set(revs) != set(ids):
        return None
    return ids, int(m.group(2)), revs


def prompt_credit(prompt, fold):
    """The recorder's `prompt_ok` (plan step 5, pure): is the reviewer's own first prompt the whole prompt the hook builds
    for the header's (claim, revision, round)? Each block is rebuilt from the claim AS OF the revision its block line
    names (`Fold.dossier(cid, revision)`), so amending one claim of a batch changes no block of a sibling that was not
    amended and a legitimate verdict on the sibling stays credited; the amended claim's own old-revision verdicts are
    audit-only because a verdict binds to the claim's current revision (the fold). Any difference anywhere in the
    prompt, or a header that does not parse, an unknown id or a revision above the claim's current one, is False."""
    hdr = parse_reviewer_header(prompt)
    if hdr is None:
        return False
    ids, rnd, revs = hdr
    if any(cid not in fold.claims or not 1 <= revs[cid] <= fold.claims[cid].revision for cid in ids):
        return False
    return _norm_prompt(prompt) == _norm_prompt(reviewer_prompt([fold.dossier(cid, revs[cid]) for cid in ids], rnd))


def _header_detail(prompt):
    """The cause line of a `header` refusal: the ids the header names against the claim blocks the prompt carries (CAND-13: one
    block for three ids), else the generic malformed text."""
    p = _norm_prompt(prompt)
    m = _HDR.match(p)
    if m:
        ids = [x.strip() for x in m.group(1).split(",") if x.strip()]
        blocks = [cid for cid, _rev in _BLK.findall(p)]
        if ids and set(ids) != set(blocks):
            return (f"the header names {len(ids)} claim id(s) ({', '.join(ids)}) but the prompt has {len(blocks)} claim block(s) "
                    f"({', '.join(blocks) or 'none'}): one block per id, copied from your task prompt, or launch only the ids you have blocks for")
    return "claim_ids/round header or claim block line is malformed"


def _round_cause(c, rnd):
    """Why a round is not open on a historic replay `ORPHANED(ceiling)` row (C4): its owner reached the open audit debt cap before the
    claim could open a round, so a relaunch or a re-register does not help. No current count is stated (closing a claim lowers open debt).
    The exits are a decision or an amendment. Closing an open claim (PASS, REFUTED, DEFERRED, or CORRECTED) or a never-audited hand-off
    releases open audit debt; once the owner has room again, an unjudged ceiling orphan takes main decision re-audit (`Fold.reaudit_open`)."""
    if c is not None and c.state == "ORPHANED" and getattr(c, "cause", None) == "ceiling":
        cap = S.const("C4_rounds_per_owner")
        return (f"; the claim is ORPHANED: its owner reached the cap of {cap} open audit debt rounds (C4_rounds_per_owner) before this "
                "claim could open a round; do not relaunch or re-register it: decide or amend the claim (closing an open claim (PASS, "
                "REFUTED, DEFERRED, or CORRECTED) or a never-audited hand-off releases open audit debt; once the owner has room again, a "
                "ceiling orphan no reviewer ever judged takes main decision re-audit)")
    return ""


def _first_diff_detail(got, want):
    """The `prompt_mismatch` cause: the first line (1-based) where the two normalized prompts differ, with both lines. When one
    prompt is a prefix of the other, the first line past the shorter one is shown against `(end of prompt)`. The gate keeps only the first
    `DETAIL_MAX_CHARS` of the detail, so each line gets half of what is left after the fixed text (at most 200 characters), and a longer
    line is shown as a window that starts a little before its first differing character."""
    gl, wl = got.split("\n"), want.split("\n")
    n = next((i for i in range(min(len(gl), len(wl))) if gl[i] != wl[i]), min(len(gl), len(wl)))
    g = gl[n] if n < len(gl) else None
    w = wl[n] if n < len(wl) else None
    col = 0
    if g is not None and w is not None:
        col = next((i for i in range(min(len(g), len(w))) if g[i] != w[i]), min(len(g), len(w)))
    head = f"the prompt differs from the hook-built prompt; line {n + 1} is '' but the hook built ''"
    cap = max(20, min(200, (S.DETAIL_MAX_CHARS - len(head) - 14) // 2))

    def show(s):
        if s is None:
            return "(end of prompt)"
        start = max(0, col - 20) if len(s) > cap else 0
        out = s[start:start + cap]
        return ("..." if start else "") + out + ("..." if start + cap < len(s) else "")

    return f"the prompt differs from the hook-built prompt; line {n + 1} is '{show(g)}' but the hook built '{show(w)}'"


def check_launch(prompt, fold):
    """Launch check of `claim-reviewer` (plan step 4, pure): returns (None, hdr) when the prompt is the hook-built prompt
    for open rounds with a free vote seat, else (kind, detail) with kind one of `launch_denied_kinds`:
    `header` (unparseable), `round` (an id without an open round at the header's round: never dispatched, closed or voided by `withdraw` or `rev_exhausted`,
    decided), `prompt_mismatch` (a round is open and the prompt differs from the hook-built prompt anywhere,
    a block of an earlier revision included: the deny carries the fresh prompt, R19-B-2), `seat_cap` (the claim's allowed vote
    launches, `Fold.launch_cap`, already made). One meaning each: a stale block of a claim whose round is not open is `round`, never `prompt_mismatch`."""
    hdr = parse_reviewer_header(prompt)
    if hdr is None:
        return "header", _header_detail(prompt)
    ids, rnd, revs = hdr
    for cid in ids:
        c = fold.claims.get(cid)
        if c is None or c.state != "PENDING" or c.round != rnd or rnd not in c.opened:
            return "round", f"claim {cid}: no open round {rnd}" + _round_cause(c, rnd)
    got, want = _norm_prompt(prompt), _norm_prompt(reviewer_prompt([fold.dossier(cid) for cid in ids], rnd))
    if got != want:
        # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_render.py check_launch prompt_mismatch detail now names the first differing normalized line and both lines;
        # failure was "the prompt differs from the hook-built prompt"; verdict: HOOK-WRONG; evidence: a first-launch deny of an agent call had no readable cause;
        # action: hook fixed, test added (test_claim_gate_decision.py test_*).
        return "prompt_mismatch", _first_diff_detail(got, want)
    # the cap is per claim (`Fold.launch_cap`): two seats for a plain claim, three on a disagreement or for a critical or irreversible claim
    # (policy `seat_policy` in the schema; `always3` gives `seat_cap` for every claim)
    full = [cid for cid in ids if fold.claims[cid].votes.get(rnd, 0) >= fold.launch_cap(fold.claims[cid])]
    if full:
        n = fold.claims[full[0]].votes.get(rnd, 0)
        return "seat_cap", f"round {rnd} of claim {full[0]} already has {n} vote launches, its allowed number now"
    return None, hdr


# ---- reviewer report: the one parser of the recorder (slice S2) ---------------------------------------------------
REPORT_MAX_CHARS = 1024 * 1024        # a longer report is read as its head and its tail of half this length each (the sections of a batch are far shorter)
MAX_SECTIONS = 16                     # sections of one report that are read: the header names at most `batch_cap` ids, so a longer
#                                       report names unknown ids or repeats; the cap bounds the rows one report can write
LINE_MAX_CHARS = 2000                 # one line of a report is read to this length only (an id, a key line and a token are far shorter)
SECTIONS_SCAN_MAX = 64                # distinct ids whose section is kept while scanning; an id of `wanted` (the header's) is always kept
# The three line patterns below have no two adjacent quantifiers over the same characters and no lazy group before a whitespace
# quantifier, so a line of any length is matched in time linear in its length (R1-B-1: `[ \t]*[-*]?[ \t]*` and `(.*?)[ \t]*$` cost
# O(n^2) on a line of blanks). The text a group keeps is stripped in code, not by the pattern.
_CLAIM_ID_LINE = re.compile(r"^#{3,4}[ \t]+Claim ID:(.*)$", re.I)
_HEADING_LINE = re.compile(r"^#{3,4}[ \t]+(.*)$")
_BOLD_HEADING_LINE = re.compile(
    r"^[ \t]*\*\*(claim \(as received\)|evidence examined|verdict|reasoning|finding)(?::\*\*(.*)|\*\*:(.*)|\*\*[ \t]*)$",
    re.I,
)
_FINDING_LINE = re.compile(
    r"^[ \t]*(?:[-*][ \t]*)?(?:\*\*(scope|impact|cost|detail)(?::\*\*(.*)|\*\*[ \t]*:(.*))|(scope|impact|cost|detail)[ \t]*:(.*))$",
    re.I,
)
# A line after `detail:` that ends it: a tag such as `<SubagentHandback>` (a text-form hand-back wrapper), a `#` heading or a code fence.
_DETAIL_STOP = re.compile(r"^[ \t]*(?:<[A-Za-z/]|#{1,6}[ \t]|`{3})")
_ID_STRIP = "`*_<>\"' "
_TOKEN_STRIP = "`*_ ."


def _verdict_token(body):
    """The verdict of a `### Verdict` body: its first non-blank line, markup (`*`, backticks, `_`) and a final dot stripped,
    upper-cased, and it must be exactly one of the schema `verdict` values. The template line `CONFIRM | REFUTE |
    INSUFFICIENT`, a sentence, or a value with extra words is no verdict (the section then counts as not parsed)."""
    for ln in body:
        if ln.strip():
            tok = ln.strip().strip(_TOKEN_STRIP).upper()
            return tok if tok in S.schema()["enums"]["verdict"] else None
    return None


def _finding_of(body):
    """The finding dict {scope, impact, cost, detail} of a `### Finding` body, or None when one of the four lines is missing,
    a value is outside its schema enum (the template line `scope: wording | premise | core` included) or the detail is blank. The
    first line of each key counts; detail also takes the lines that follow it up to a wrapper tag line, a `#` heading or a code
    fence (one line after the whitespace collapse, clipped to the item cap)."""
    enums, got, last = S.schema()["enums"], {}, None
    for ln in body:
        m = _FINDING_LINE.match(ln)
        if m:
            last = (m.group(1) or m.group(4)).lower()
            val = m.group(2) if m.group(2) is not None else m.group(3) if m.group(3) is not None else m.group(5)
            got.setdefault(last, [val.lstrip(" \t")])
        elif last == "detail" and ln.strip():
            if _DETAIL_STOP.match(ln):                  # a wrapper tag, a heading or a fence ends the detail (R1-w7design-4 b)
                last = None
            else:
                got["detail"].append(ln)
    out = {}
    for key, order, fold_case in (("scope", enums["finding_scope"], str.lower), ("impact", enums["finding_impact"], str.lower),
                                  ("cost", enums["finding_cost"], str.upper)):
        val = fold_case(" ".join(got.get(key, [""])).strip().strip(_TOKEN_STRIP))
        if val not in order:
            return None
        out[key] = val
    detail = S.norm_text(" ".join(got.get("detail", [])))
    if not detail:
        return None
    out["detail"] = _clip(detail, S.const("supplement_item_max_chars"))
    return out


def _head_and_tail(text):
    """A report longer than `REPORT_MAX_CHARS` as its head and its tail, each of half that length cut at a line end, so a verdict
    section at the END of a long report is still read (R4-A-4: a head-only window drops a valid input that comes last)."""
    half = REPORT_MAX_CHARS // 2
    head, tail = text[:half], text[-half:]
    cut = head.rfind("\n")
    head = head[:cut + 1] if cut >= 0 else ""
    cut = tail.find("\n")
    tail = tail[cut + 1:] if cut >= 0 else ""
    return head + "\n" + tail


def _fenced_lines(lines):
    """The indices of the lines inside a CLOSED code fence, fence lines included (R4-A-5: a heading or a `### Claim ID:` line
    that a reviewer quotes in a fence starts no section). The rule of the S3 author parser (`_claim_author._scan_fences`): an
    opening fence is a line of three or more backticks whose info string holds no backtick; it closes at the next line of at
    least as many backticks and nothing else; a fence that never closes is no fence. Linear in the lines: an opening that finds no
    close rules out every later opening of at least as many backticks."""
    inside, i, n, dead = set(), 0, len(lines), None
    while i < n:
        s = lines[i].strip()
        ticks = len(s) - len(s.lstrip("`"))
        if ticks >= 3 and "`" not in s[ticks:] and (dead is None or ticks < dead):
            j = i + 1
            while j < n:
                t = lines[j].strip()
                if len(t) >= ticks and t == "`" * len(t):
                    break
                j += 1
            if j < n:
                inside.update(range(i, j + 1))
                i = j + 1
                continue
            dead = ticks
        i += 1
    return inside


class Reason(str):
    """The reason text of a section (`### Reasoning`), carrying the collapsed `### Evidence examined` text as `.evidence`: the
    recorder looks for a `read:` or `path:line` cite in either place (the prompt names the Reasoning one, seats also write it under
    Evidence). It is a plain `str` for every other use."""
    evidence = ""


def parse_reviewer_report(text, wanted=()):
    """The sections of a `claim-reviewer` report (agent file, Report Format): a list of `(claim_id, verdict, finding, parsed_ok,
    reason)`, one per distinct `### Claim ID: <id>` in report order (the first section of an id; a later one is no section), at
    most `MAX_SECTIONS`. `wanted` (the ids the prompt header names) are kept first: sections of other ids fill what is left of
    `MAX_SECTIONS`, so a valid verdict after many quoted or foreign ids is not lost (R4-A-4). A line inside a closed code fence is
    body text, never a heading (R4-A-5). A report longer than `REPORT_MAX_CHARS` is read as its head and its tail. `verdict` is one of the schema values
    or None, `parsed_ok` is `verdict is not None`, `finding` is the dict of the section's `### Finding` block or None (never a list,
    and it is returned whatever the verdict is: the recorder keeps it only for a non-CONFIRM one), `reason` is the collapsed text
    of `### Reasoning` (empty when absent, uncut). The first `### Verdict`, `### Finding` and `### Reasoning` heading of a section
    counts. A section whose id is blank is no section. Total: any input that is not a string, an empty or over-long text, binary
    garbage and a report with no section give a list (empty for the last), never an exception. This is DATA extraction from a
    structured section; no verdict is read from prose anywhere else (`test_no_prose_verdict.py`)."""
    if not isinstance(text, str):
        return []
    if len(text) > REPORT_MAX_CHARS:
        text = _head_and_tail(text)
    lines = [ln[:LINE_MAX_CHARS] for ln in text.splitlines()]
    fenced = _fenced_lines(lines)
    wanted = {w for w in wanted if isinstance(w, str)} if isinstance(wanted, (list, tuple, set, frozenset)) else set()
    out, seen, cur = [], set(), None
    for i, ln in enumerate(lines):
        if i in fenced:
            if cur is not None and not cur["skip"] and cur["name"] is not None:
                cur["heads"][cur["name"]].append(ln)
            continue
        m = _CLAIM_ID_LINE.match(ln)
        if m:
            parts = m.group(1).strip(" \t").strip(_ID_STRIP).split()
            cid = parts[0][:120] if parts else ""
            cur = {"id": cid, "heads": {}, "name": None, "skip": True}
            if cid and cid not in seen and (len(out) < SECTIONS_SCAN_MAX or cid in wanted):
                seen.add(cid)
                out.append(cur)
            continue
        if cur is None:
            continue
        hm = _HEADING_LINE.match(ln)
        bm = None if hm else _BOLD_HEADING_LINE.match(ln)
        h = hm or bm
        if h:
            name = h.group(1).strip(" \t").rstrip(":").strip().lower()
            cur["skip"] = name in cur["heads"]
            if not cur["skip"]:
                cur["heads"][name] = []
                if bm is not None:
                    inline = (bm.group(2) if bm.group(2) is not None else bm.group(3) or "").strip()
                    if inline:
                        cur["heads"][name].append(inline)
            cur["name"] = name
        elif not cur["skip"] and cur["name"] is not None:
            cur["heads"][cur["name"]].append(ln)
    res = []
    for sec in out:
        verdict = _verdict_token(sec["heads"].get("verdict", []))
        reason = Reason(S.norm_text(" ".join(sec["heads"].get("reasoning", []))))
        reason.evidence = S.norm_text(" ".join(sec["heads"].get("evidence examined", [])))
        res.append((sec["id"], verdict, _finding_of(sec["heads"].get("finding", [])), verdict is not None, reason))
    chosen = [i for i, r in enumerate(res) if r[0] in wanted][:MAX_SECTIONS]
    room = MAX_SECTIONS - len(chosen)
    for i, r in enumerate(res):
        if r[0] not in wanted and room > 0:
            chosen.append(i)
            room -= 1
    return [res[i] for i in sorted(chosen)]


# ---- hand-back annotation: per-owner claim summary for main (canon clause 18) ---------------------------------
HANDBACK_MARKERS = {
    "PASS": "PASS",
    "FAIL": "FAIL",
    "UNRESOLVED": "UNRESOLVED",
    "PENDING": "INTERIM",
    "REGISTERED": "NOT AUDITED",
    "AWAITING_MAIN": "AWAITING_MAIN",
    "ORPHANED": "ORPHANED",
    "DEFERRED": "DEFERRED",
    "CORRECTED": "CORRECTED",
    "REFUTED": "REFUTED",
    "NO_CLAIM": "NO CLAIM",
}
HANDBACK_CLOSED = frozenset(("PASS", "DEFERRED", "CORRECTED", "REFUTED"))
HANDBACK_MAX_CLAIMS = 20
_HANDOFF_CLAIM_CAUSES = frozenset(("handed", "handed-main", "handed-timer", "revision-cap", "never-dispatched", "never-audited"))


def _handback_markers():
    """Marker words per state: module defaults equal to schema `handback_markers`, reading the schema key when present."""
    m = S.schema().get("handback_markers")
    if isinstance(m, dict):
        return {**HANDBACK_MARKERS, **{k: v for k, v in m.items() if isinstance(k, str) and isinstance(v, str) and v}}
    return dict(HANDBACK_MARKERS)


def _round_info(cur, rnd):
    for r in cur.get("rounds") or ():
        if isinstance(r, dict) and r.get("round") == rnd:
            return r
    return {}


def _handback_hold_state(fold, owner, owned, needs_main):
    h = (getattr(fold, "holds", None) or {}).get(owner)
    if not isinstance(h, dict):
        return "none", ""
    if h.get("live"):
        return "live", ""
    c8 = S.const("C8_author_hold_ceiling")
    has_open = any(c.state not in HANDBACK_CLOSED for c in owned)
    if h.get("stops", 0) >= c8 and (not owned or has_open or owner in needs_main):
        return "released:ceiling", "ceiling"
    if owner in needs_main:
        return "released:needs-main", "needs-main"
    for c in owned:
        if c.state in ("AWAITING_MAIN", "ORPHANED") and c.cause in _HANDOFF_CLAIM_CAUSES:
            cause = _clip(c.cause, 40)
            return f"released:{cause}", cause
    return "ended", ""


def _handback_release_line(fold, owner, release_cause, needs_main):
    h = (getattr(fold, "holds", None) or {}).get(owner)
    c8 = S.const("C8_author_hold_ceiling")
    if release_cause == "ceiling":
        stops = h.get("stops", 0) if isinstance(h, dict) else c8
        return f"[RELEASED] author stop released unverified after {stops} held stops; claims handed to main (re-audit owner: main); report is unverified"
    nm = needs_main.get(owner)
    if isinstance(nm, dict):
        raw_names = nm.get("names") or []
        shown = ", ".join(_clip(x, 60) for x in raw_names[:6])
        if len(raw_names) > 6:
            shown += f" (+{len(raw_names) - 6})"
        suffix = f": register {shown}" if shown else ""
        return f"[RELEASED] handed to main (needs-main){suffix}; report is unverified"
    if release_cause:
        return f"[RELEASED] author hold released ({release_cause}); claims handed to main (re-audit owner: main); report is unverified"
    return ""


def _handback_claim_lines(fold, c, markers):
    d = fold.dossier(c.claim_id)
    cid = _clip(d.get("claim_id", c.claim_id), 80)
    raw_label = d.get("label")
    label_part = f' "{_clip(raw_label, 60)}"' if raw_label else ""
    state = d.get("state", c.state)
    cause = _clip(d.get("cause") or "", 60)
    rev = d.get("revision_current", getattr(c, "revision", 1))
    revs = d.get("revisions") or []
    cur = revs[-1] if revs and isinstance(revs[-1], dict) else {}
    cur_rnd = getattr(c, "round", 0)
    rnd_info = _round_info(cur, cur_rnd)
    seats = rnd_info.get("seats") or []
    findings = rnd_info.get("findings") or cur.get("findings") or []
    blk_fn = getattr(fold, "blocking", None)
    is_blk = bool(blk_fn(c)) if callable(blk_fn) else False
    blk_str = "blocking" if is_blk else "non-blocking"
    opts_fn = getattr(fold, "decision_options", None)
    opts = list(opts_fn(c)) if callable(opts_fn) else []

    if state == "PASS":
        m = markers["PASS"]
        p = d.get("pass") or {}
        q = p.get("quorum") or {}
        conf = q.get("confirm", sum(1 for x in seats if x.get("verdict") == "CONFIRM"))
        seats_n = q.get("seats", len(seats))
        p_rnd = p.get("round", cur_rnd)
        p_rev = p.get("revision", rev)
        sup_by = d.get("pass_superseded_by")
        sup_part = f" (superseded by {_clip(sup_by, 40)})" if sup_by else ""
        ev = cur.get("evidence") or []
        ev_shown = [_clip(e, 80) for e in ev[:2]]
        ev_str = ", ".join(ev_shown) if ev_shown else "none"
        if len(ev) > 2:
            ev_str += f" (+{len(ev) - 2})"
        confs = p.get("confirmers") or []
        conf_reason = next((_clip(x.get("reason"), 120) for x in confs if isinstance(x, dict) and _s(x.get("reason")).strip()), "")
        reason_part = f"; reason: {conf_reason}" if conf_reason else ""
        return [
            f"[{m}] {cid}{label_part}: {conf}/{seats_n} confirm, round {p_rnd}, rev {p_rev}{sup_part}",
            f"  claim: {_clip(cur.get('text', ''), 160)}",
            f"  evidence: {ev_str}{reason_part}",
        ]

    if state == "FAIL":
        m = markers["FAIL"]
        sev = d.get("sev", getattr(c, "sev", 1))
        refute_n = sum(1 for x in seats if x.get("verdict") == "REFUTE")
        line2 = f"  finding: {_finding_line(findings[0], 200)}" if findings else f"  claim: {_clip(cur.get('text', ''), 160)}"
        if opts:
            action = "next: main decision (" + ", ".join(_clip(o, 20) for o in opts) + ")"
        elif not is_blk and sev == 1:
            action = "next: author acknowledge or hook-rule defer"
        elif not is_blk and sev == 2:
            action = "next: author correct with ref or amend"
        else:
            action = "next: amend claim or hand to main"
        return [
            f"[{m} grade {sev}] {cid}{label_part}: {blk_str}, {refute_n}/{len(seats)} refute, round {cur_rnd}, rev {rev}",
            line2,
            f"  {action}",
        ]

    if state == "UNRESOLVED":
        m = markers["UNRESOLVED"]
        conf = sum(1 for x in seats if x.get("verdict") == "CONFIRM")
        ref = sum(1 for x in seats if x.get("verdict") == "REFUTE")
        insuff = sum(1 for x in seats if x.get("verdict") == "INSUFFICIENT")
        noseat = sum(1 for x in seats if x.get("verdict") == "NOSEAT")
        votes = f"{conf} confirm, {ref} refute, {insuff} insufficient" + (f", {noseat} noseat" if noseat else "")
        line2 = f"  finding: {_finding_line(findings[0], 200)}" if findings else f"  claim: {_clip(cur.get('text', ''), 160)}"
        action = "next: main decision (" + ", ".join(_clip(o, 20) for o in opts) + ")" if opts else "next: amend or hand to main"
        if insuff or noseat:                              # a quorum that lacked seats is not relaunched by any hook
            action += "; no automatic relaunch (a new audit round is a main decision)"
        return [
            f"[{m}] {cid}{label_part}: {blk_str}, split votes ({votes}), round {cur_rnd}, rev {rev}",
            line2,
            f"  {action}",
        ]

    if state == "PENDING":
        m = markers["PENDING"]
        answered = sum(1 for x in seats if x.get("verdict") != "NOSEAT")
        launched = len(rnd_info.get("launchers") or getattr(c, "launchers", {}).get(cur_rnd, []))
        action = ("next: dispatch reviewer seats by id (no reviewer launched yet)"
                  if launched == 0 else f"next: wait for remaining reviewer seats (round {cur_rnd} in progress)")
        return [
            f"[{m}] {cid}{label_part}: {answered} of {launched} seats answered in round {cur_rnd}, rev {rev}",
            f"  claim: {_clip(cur.get('text', ''), 160)}",
            f"  {action}",
        ]

    if state == "REGISTERED":
        m = markers["REGISTERED"]
        cause_part = f" ({cause})" if cause else ""
        return [
            f"[{m}] {cid}{label_part}: never dispatched{cause_part}, rev {rev}",
            f"  claim: {_clip(cur.get('text', ''), 160)}",
            "  next: dispatch by id via claim-audit-dispatcher before relying on it",
        ]

    if state == "AWAITING_MAIN":
        m = markers["AWAITING_MAIN"]
        decided = _clip(d.get("decided", getattr(c, "decided", "")) or "", 40)
        dec_part = f", decided={decided}" if decided else ""
        line2 = f"  finding: {_finding_line(findings[0], 200)}" if findings else f"  claim: {_clip(cur.get('text', ''), 160)}"
        if opts:
            action = "next: main decision (" + ", ".join(_clip(o, 20) for o in opts) + ")"
        elif decided:
            action = f"next: carry out decision {decided}"
        else:
            action = "next: main decision or amend claim"
        return [
            f"[{m}] {cid}{label_part}: cause {cause or 'handed'}{dec_part}, {blk_str}, rev {rev}",
            line2,
            f"  {action}",
        ]

    if state == "ORPHANED":
        m = markers["ORPHANED"]
        tag = f"{m} {cause}" if cause else m
        if opts:
            action = "next: main decision (" + ", ".join(_clip(o, 20) for o in opts) + ")"
        elif cause == "ceiling":
            action = "next: free C4 rounds first, then decide or re-audit"
        else:
            action = "next: decide or re-audit via main decision"
        return [
            f"[{tag}] {cid}{label_part}: {blk_str}, rev {rev}",
            f"  claim: {_clip(cur.get('text', ''), 160)}",
            f"  {action}",
        ]

    if state == "DEFERRED":
        m = markers["DEFERRED"]
        cause_part = f" ({cause})" if cause else ""
        if cause == "hook-rule":
            action = "next: grade-1 non-blocking FAIL deferred by hook-rule; re-declare if verification is needed"
        else:
            action = f"next: deferred ({cause or 'closed'}); re-declare under a fresh label if verification is needed"
        return [
            f"[{m}] {cid}{label_part}{cause_part}: closed without PASS, rev {rev}",
            f"  claim: {_clip(cur.get('text', ''), 160)}",
            f"  {action}",
        ]

    if state == "CORRECTED":
        m = markers["CORRECTED"]
        cause_part = f" ({cause})" if cause else ""
        succ_id = d.get("successor", getattr(c, "successor", None))
        claims_map = getattr(fold, "claims", None) or {}
        succ_c = claims_map.get(succ_id) if isinstance(succ_id, str) else None
        succ_state = _clip(succ_c.state, 30) if succ_c is not None else "unknown"
        succ_part = f" -> {_clip(succ_id, 60)} ({succ_state})" if succ_id else ""
        if succ_id:
            action = (f"next: verified via successor {_clip(succ_id, 60)} (PASS)"
                      if succ_state == "PASS" else f"next: complete successor {_clip(succ_id, 60)} ({succ_state})")
        elif cause == "withdrawn":
            action = "next: withdrawn before audit; declare a replacement claim if needed"
        else:
            action = f"next: closed ({cause or 'corrected'}); declare a new claim if re-verification is needed"
        return [
            f"[{m}] {cid}{label_part}{cause_part}{succ_part}: rev {rev}",
            f"  claim: {_clip(cur.get('text', ''), 160)}",
            f"  {action}",
        ]

    if state == "REFUTED":
        m = markers["REFUTED"]
        ref_val = d.get("ref") or getattr(c, "ref", None) or cause or getattr(c, "decided", "")
        ref_part = f"ref {_clip(ref_val, 100)}" if ref_val else "ref ledger-row"
        return [
            f"[{m}] {cid}{label_part}: {ref_part}, rev {rev}",
            f"  claim: {_clip(cur.get('text', ''), 160)}",
            "  next: claim refuted (false); do not rely on it; declare a replacement claim if needed",
        ]

    tag = _clip(state, 40) or "UNKNOWN"
    return [
        f"[{tag}] {cid}{label_part}: rev {rev}",
        f"  claim: {_clip(cur.get('text', ''), 160)}",
        "  next: inspect claim state in ledger",
    ]


def handback_lines(fold, owner, *, author_type=None, cap=8500, skip_ids=()):
    """Per-owner claim result lines for main from `fold` only (canon clause 18): header plus at most 3 lines per claim,
    one marker per state, non-PASS first, at most 20 claims, total <= `cap` chars. Pure, no I/O.
    `skip_ids`: claims whose dispatcher still runs; their lines are left out (the header counts stay those of all the owner's claims)."""
    if not isinstance(cap, int) or isinstance(cap, bool) or cap <= 0:
        return []
    markers = _handback_markers()
    claims_map = (getattr(fold, "claims", None) or {}) if fold is not None else {}
    holds_map = (getattr(fold, "holds", None) or {}) if fold is not None else {}
    needs_main = (getattr(fold, "needs_main", None) or {}) if fold is not None else {}
    owned = [c for c in claims_map.values() if getattr(c, "owner", None) == owner]
    author_agents = set(S.schema().get("author_agents") or ())
    if not owned and owner not in holds_map and owner not in needs_main and author_type not in author_agents:
        return []

    owner_s = _s(owner)
    agent_id = _clip(owner_s.rsplit(":", 1)[-1] if ":" in owner_s else owner_s, 80) or "unknown"
    n = len(owned)
    p = sum(1 for c in owned if c.state == "PASS")
    o = sum(1 for c in owned if c.state not in HANDBACK_CLOSED)
    hold_state, release_cause = _handback_hold_state(fold, owner, owned, needs_main)

    if n == 0:
        rel_str = "NOT RELIABLE (zero claims)"
    elif p == n:
        rel_str = f"RELIABLE (all {n} {'claim' if n == 1 else 'claims'} PASS)"
    else:
        rel_str = f"NOT RELIABLE ({n - p} of {n} not PASS)"

    header = f"[claim-result] agent {agent_id}: {n} {'claim' if n == 1 else 'claims'}; PASS {p}, open {o}; hold {hold_state}; {rel_str}"
    out = [header]
    release_line = _handback_release_line(fold, owner, release_cause, needs_main)
    if release_line:
        out.append(release_line)

    if n == 0:
        m = markers["NO_CLAIM"]
        h = holds_map.get(owner)
        c8 = S.const("C8_author_hold_ceiling")
        extra = []
        nm = needs_main.get(owner)
        if isinstance(nm, dict) and nm.get("names"):
            shown = ", ".join(_clip(x, 60) for x in nm["names"][:6])
            if len(nm["names"]) > 6:
                shown += f" (+{len(nm['names']) - 6})"
            extra.append(f"needs-main: {shown}")
        if isinstance(h, dict) and not h.get("live") and h.get("stops", 0) >= c8:
            extra.append(f"released after {h.get('stops', 0)} held stops")
        tail = ("; " + "; ".join(extra)) if extra else ""
        out.append(f"[{m}] author stopped with 0 claims registered{tail}; report is unverified")
        out.append("  next: register claims via claim-audit-dispatcher (a zero-claim return is not allowed)")
        if len("\n".join(out)) > cap:
            return [_clip(ln, max(0, cap // len(out) - 1)) for ln in out] if cap >= len(out) else [_clip(header, cap)]
        return out

    # HOOK-CHANGE-TRIAGE 2026-11-29: _claim_render.py handback_lines leaves out the claims of `skip_ids` (live dispatcher);
    # failure was "the live claim's line listed with the FAIL one"; verdict: HOOK-WRONG;
    # evidence: .claude/hooks/tests/claim_audit/test_claim_main_stop.py TestHandbackLiveDispatcher; action: hook fixed.
    ordered = sorted((c for c in owned if c.claim_id not in skip_ids), key=lambda c: 1 if c.state == "PASS" else 0)
    capped = ordered[:HANDBACK_MAX_CLAIMS]
    if len("\n".join(out)) > cap:
        return [_clip(header, cap)]
    included = 0
    for i, c in enumerate(capped):
        clines = _handback_claim_lines(fold, c, markers)
        rem = len(ordered) - (i + 1)
        suffix = [f"(+{rem} more claims)"] if rem > 0 else []
        if len("\n".join(out + clines + suffix)) <= cap:
            out.extend(clines)
            included += 1
        else:
            break
    omitted = len(ordered) - included
    if omitted > 0:
        more = f"(+{omitted} more claims)"
        if len("\n".join(out + [more])) <= cap:
            out.append(more)
    return out
