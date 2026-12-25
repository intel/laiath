#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pr_judge.py - option-pipeline judgement of an UNPROVEN reach key (plan.md 2.2).

Derives the decision / pipeline-record ids of a judged item, prints the `JUDGE` question line, verifies a recorded
judgement (V1-V4) and applies the mechanical guards (G1-G2). No subprocess, no git, no network. Trusted-root code.
"""
import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide  # noqa: E402

ALTS = {
    "shared": ("unrelated", "static-accept", "fail-unproven"),
    "direct": ("static-accept", "fail-unproven"),
}
PR_ID_RE = re.compile(r"^pr-[a-z0-9][a-z0-9-]{2,63}$")
SLUG_MAX = 40
EVIDENCE_MAX = 10


def _slug(item: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", str(item).lower()).strip("-") or "item"
    if len(base) > SLUG_MAX:
        digest = hashlib.sha1(str(item).encode("utf-8")).hexdigest()[:6]
        base = base[:SLUG_MAX].rstrip("-") + "-" + digest
    return base


def ids(head: str, item: str) -> Tuple[str, str]:
    h8 = re.sub(r"[^a-z0-9]", "", str(head).lower())[:8] or "nohead"
    slug = _slug(item)
    return f"d-prj-{h8}-{slug}", f"pr-prj-{h8}-{slug}"


def question_line(pr: dict, head: str, item: dict) -> str:
    d_id, pr_id = ids(head, item["key"])
    cls = item.get("cls") or "direct"
    allowed = "|".join(ALTS.get(cls, ALTS["shared"]))
    evidence = list(item.get("evidence") or [])[:EVIDENCE_MAX]
    locs = item.get("finding_locs") or []
    same = item.get("same_file_items") or []
    ev_txt = ", ".join(str(e) for e in evidence) if evidence else "none"
    loc_txt = ", ".join(str(x) for x in locs) if locs else "none"
    same_txt = ", ".join(str(x) for x in same) if same else "none"
    n = pr.get("number", pr.get("n", "?"))
    return (
        f"JUDGE {d_id} {pr_id} {item['key']} class={cls} allowed={allowed} | PR #{n} head {str(head)[:12]}: "
        f"the review could not prove {item['key']} (status {item.get('status', '?')}, reason {item.get('unrun_reason', '?')}). "
        f"Diff evidence: {ev_txt}. Findings at these files: {loc_txt}. Same-file items that ran: {same_txt}. "
        "Choose unrelated (the changed lines are not on this item's path; cite file:line), static-accept (the diff "
        "reaches it; cite file:line showing no behaviour change on it) or fail-unproven (it may change and no run proves it)."
    )


def _invalid(why: str, pr_id: str, chosen: Optional[str] = None, rec: Optional[dict] = None) -> Dict[str, Any]:
    return {"valid": False, "chosen": chosen, "why": why, "pr_id": pr_id, "scout": None, "reviewers": [], "tier": None}


def _latest_row(ledger: str, d_id: str) -> Optional[dict]:
    found = None
    try:
        with open(ledger, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    d = (json.loads(line) or {}).get("decision") or {}
                except ValueError:
                    continue
                if isinstance(d, dict) and d.get("id") == d_id:
                    found = d
    except OSError:
        return None
    return found


def verify(root: Optional[str], d_id: str, pr_id: str, cls: str, lib=None) -> Dict[str, Any]:
    lib = lib or decide.load_lib()
    root = root or decide.get_root(lib, None)
    # V1
    row = _latest_row(lib.ledger_path(root), d_id)
    if row is None:
        return _invalid("ledger-missing", pr_id)
    chosen = row.get("chosen")
    if chosen not in ALTS.get(cls, ()):
        return _invalid("alt-not-allowed", pr_id, chosen)
    if row.get("pipeline_ref") != pr_id:
        return _invalid("ref-mismatch", pr_id, chosen)
    # V2
    if not PR_ID_RE.match(pr_id):
        return _invalid("record-missing", pr_id, chosen)
    suffix = "__" + pr_id + ".json"
    paths = list(lib._scan(os.path.join(root, "records"), lambda n: n.endswith(suffix), lib.RECORD_SCAN_PIPELINE_REF))
    if not paths:
        return _invalid("record-missing", pr_id, chosen)
    path = paths[-1]
    try:
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return _invalid("record-missing", pr_id, chosen)
    if not isinstance(rec, dict) or lib.check_record(rec):
        return _invalid("record-schema", pr_id, chosen)
    syn = rec.get("synthesis") or {}
    if syn.get("not_able_to_decide") is True:
        return _invalid("not-able-to-decide", pr_id, chosen)
    if lib.record_consistency_error(rec, chosen):
        return _invalid("record-consistency", pr_id, chosen)
    # V3
    prov = lib.record_provenance_error(root, rec, rec.get("session_id"), path)
    if prov:
        return _invalid("provenance:" + str(prov), pr_id, chosen)
    # V4
    tier = rec.get("tier")
    if isinstance(tier, dict):
        tier = tier.get("level")
    if tier not in ("T1", "T2"):
        return _invalid("tier", pr_id, chosen)
    return {
        "valid": True, "chosen": chosen, "why": "ok", "pr_id": pr_id,
        "scout": (rec.get("scout") or {}).get("agent_id"),
        "reviewers": [r.get("agent_id") for r in rec.get("reviews") or [] if isinstance(r, dict)],
        "tier": tier,
    }


def apply_guards(v: Optional[dict], cls: str, evidence_files: set, finding_files_med_up: set,
                 rtr_added: bool) -> Dict[str, Any]:
    if not v or not v.get("valid"):
        why = (v or {}).get("why", "missing")
        return {"effective": "fail-unproven", "overridden": "invalid:" + str(why)}
    chosen = v.get("chosen")
    if chosen == "unrelated" and cls == "direct":
        return {"effective": "fail-unproven", "overridden": "G1"}
    if chosen == "static-accept" and (rtr_added or (set(evidence_files) & set(finding_files_med_up))):
        return {"effective": "fail-unproven", "overridden": "G2"}
    if chosen not in ALTS.get(cls, ()):
        return {"effective": "fail-unproven", "overridden": "invalid:alt-not-allowed"}
    return {"effective": chosen, "overridden": None}
