#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""review_score.py - score a PR review (plan.md section 8, report layout section 9). Report only.

    python review_score.py <task> [--draft | --check | --judge-list]

`score(inputs, policy) -> dict` is pure (the golden tests feed dicts). The loader turns the task dir files into
that dict. The policy is read from this file's own checkout (D8 (1)), never from cwd or the PR worktree.
Status is PASS or FAIL (plan.md 2). Exit codes: 0 scored (PASS or FAIL, or --draft written to review-score.draft.json only), 1 --check not
satisfied, 3 NOT-SCORED (a remediable reason on the first attempt; the second attempt always gives a verdict).
Every subprocess goes through pr_review.run_allowed (D7); this file calls none directly.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

TRUSTED_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = Path(__file__).resolve().parents[1] / "pr-review-policy.json"
SCHEMA = "laiath.pr-review-score/v3"
HARD_ORDER = ("block-finding", "tier0-fail", "required-path-no-pass", "regression", "ult-red", "harness-touched")
SEV_ORDER = {"BLOCK": 0, "HIGH": 1, "MED": 2, "LOW": 3}

# ---------------------------------------------------------------- policy


def load_policy() -> tuple[dict, str]:
    """(policy, sha256 of the file bytes). Path derives from __file__ (D8 (1), RT-1): never get_repo_root/cwd."""
    raw = POLICY_PATH.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------- log line parsers

_FAIL_ITEM = re.compile(r"^[ \t]*FAIL_ITEM[ \t]+(\S+)", re.M)
_REACH_OK = re.compile(r"^[ \t]*REACH_OK[ \t]+(\S+)", re.M)
_REACH_UNTRACE = re.compile(r"^[ \t]*REACH_UNTRACEABLE[ \t]+(\S+)", re.M)
_REACH_STATIC = re.compile(r"^[ \t]*REACH_STATIC[ \t]+(\S+)", re.M)
_REACH_EXERCISED = re.compile(r"^[ \t]*REACH_EXERCISED[ \t]+(\S+)", re.M)
_REACH_UNFORCED = re.compile(r"^[ \t]*REACH_UNFORCED[ \t]+(\S+)", re.M)
_PROMPT_TOKENS = re.compile(r"^[ \t]*PARITY_PROMPT_TOKENS[ \t]+(\S+)[ \t]+served=(\d+)", re.M)
_COUNT_KINDS = ("counter", "static", "exercised")


def _count_kinds(policy: dict) -> list[str]:
    """policy `reach.count_kinds` (RT-11): a missing `reach`, a non-list value or no valid entry -> ["counter"]."""
    reach = policy.get("reach")
    ck = reach.get("count_kinds") if isinstance(reach, dict) else None
    if not isinstance(ck, list):
        return ["counter"]
    out = [k for k in ck if isinstance(k, str) and k in _COUNT_KINDS]
    return out or ["counter"]


_PARITY_BASE = re.compile(
    r"^[ \t]*PARITY_BASE[ \t]+(\S+)[ \t]+run=(\d+)[ \t]+digest=(\S+)(?:[ \t]+kind=(\S+))?", re.M)
_PARITY_HEAD = re.compile(r"^[ \t]*PARITY_HEAD[ \t]+(\S+)[ \t]+digest=(\S+)(?:[ \t]+kind=(\S+))?", re.M)
_PARITY_TEXT = re.compile(r"^[ \t]*PARITY_TEXT[ \t]+(\S+)[ \t]+leak=(\d)[ \t]+rep=(\d)", re.M)
_PERF_POINT = re.compile(r"^[ \t]*PERF_POINT[ \t]+(\S+)[ \t]+ok=([01])", re.M)


def _perf_ratios(text: str) -> list[dict]:
    import validation_status as vs  # reuse the one PERF_RATIO parser (validation_status.py:311)
    return vs._parse_perf_ratio(text or "")


# ---------------------------------------------------------------- record integrity (D8 (3))


def record_problems(rec: dict, case: dict, head: str, base: str, task_dir=None, tree_of=None,
                    read_log=None) -> list[str]:
    """Why a run record may not be counted; empty list = counted. `tree_of(sha) -> str` gives
    `git rev-parse <sha>^{tree}`; `read_log(rec) -> str|None` reads the artifact (default: <task>/runs/<basename>)."""
    out: list[str] = []
    at_base = bool(rec.get("at_base"))
    want = base if at_base else head
    commit = str(rec.get("commit") or "")
    if not want or not commit or not (commit == want or commit.startswith(want) or want.startswith(commit)):
        out.append("commit")
    tree = rec.get("tree")
    if not tree:
        out.append("tree-missing")
    elif tree_of is not None:
        # An at-base record carries the stamp tree of the checkout `run --at-base` was dispatched from
        # (validation_status.py:4441, stamp from _ensure_stamp at :7090 = the review worktree at head),
        # so it may equal the head tree as well as the base tree.
        try:
            import validation_status as vs  # a `pr2:<measured>:<task>` value compares by its measured half
            half = vs._tree_halves(tree)[0] if isinstance(tree, str) and tree.startswith("pr2:") else tree
            if not half or half not in {tree_of(s) for s in ((base, head) if at_base else (head,)) if s}:
                out.append("tree")
        except Exception:
            out.append("tree")
    text = None
    if read_log is not None:
        text = read_log(rec)
    elif task_dir is not None and isinstance(rec.get("artifact"), str):
        p = Path(task_dir) / "runs" / re.split(r"[\\/]", rec["artifact"])[-1]
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = None
    if text is None:
        out.append("artifact")
    elif not at_base and rec.get("outcome") == "PASS":  # evidence_required proves a PASS only: a FAIL record is a real fail
        # (at-base runs: it describes the HEAD run, not judged, validation_status.py:7560)
        for ev in case.get("evidence_required") or []:
            pat = ev.get("pattern", "") if isinstance(ev, dict) else str(ev)
            if not pat:
                continue
            try:
                ok = re.search(pat, text, re.M) is not None
            except re.error:
                ok = pat in text
            if not ok:
                out.append("evidence:" + pat[:40])
    return out


def record_ok(rec: dict, case: dict, head: str, base: str, task_dir=None, tree_of=None, read_log=None) -> bool:
    return not record_problems(rec, case, head, base, task_dir, tree_of, read_log)


# ---------------------------------------------------------------- case / key evaluation helpers


def _state(case: dict) -> tuple[str, dict | None]:
    """Latest head record state: unrun | inconclusive | integrity | pass | fail."""
    runs = case.get("head_runs") or []
    if not runs:
        return "unrun", None
    last = runs[-1]
    if not last.get("fresh", False):
        return "unrun", last
    if not last.get("integrity", True):
        return "integrity", last
    oc = last.get("outcome")
    if oc == "PASS":
        return "pass", last
    if oc == "FAIL":
        return "fail", last
    return "inconclusive", last


def _base_latest(case: dict) -> dict | None:
    runs = case.get("base_runs") or []
    return runs[-1] if runs else None


def _pre_existing(case: dict) -> bool:
    """RT-S2: head FAIL contained in a valid at-base FAIL signature (same def hash)."""
    st, last = _state(case)
    b = _base_latest(case)
    if st != "fail" or b is None or b.get("outcome") != "FAIL" or not b.get("integrity", True):
        return False
    hd, bd = last.get("def_hash"), b.get("def_hash")
    if hd and bd and hd != bd:
        return False
    hs = set(_FAIL_ITEM.findall(last.get("log", "")))
    bs = set(_FAIL_ITEM.findall(b.get("log", "")))
    return bool(hs) and hs <= bs


def _base_stim_failed(b: dict | None) -> set[str] | None:
    """RT-15: stimulus names when a valid base FAIL record's only failed items are `stim-<name>`, else None."""
    if b is None or b.get("outcome") != "FAIL" or not b.get("integrity", True):
        return None
    items = _FAIL_ITEM.findall(b.get("log", ""))
    if items and all(i.startswith("stim-") for i in items):
        return {i[len("stim-"):] for i in items}
    return None


def _registry_entry(key: str) -> dict | None:
    """regress_parity REGISTRY entry of a key (trusted sibling, imported); None when unresolvable."""
    try:
        import regress_parity
        return regress_parity.resolve_key(key)
    except Exception:
        return None


def mark_model_unavailable(reach: list, quants: set) -> None:
    """Set unrun_reason model-unavailable on a static file-type quant key whose quant no recorded GGUF/candidate has."""
    import pr_impact
    skip = pr_impact.unsupported_quant_keys()
    for it in reach:
        if it.get("unrun_reason") or it.get("key") in skip:
            continue
        m = re.fullmatch(r"feature:quant-(q4-k-m|q5-k-m|q8-0)", str(it.get("key") or ""))
        if not m or m.group(1) not in quants:
            continue
        e = _registry_entry(it["key"])
        if e and e.get("kind") == "static" and any(str(o).startswith("gguf:general.file_type=")
                                                   for o in e.get("obs") or []):
            it["unrun_reason"] = "model-unavailable"


def _case_parts(case: dict) -> set[str]:
    parts = set(case.get("parts") or [])
    for k in case.get("keys") or []:
        if ":" in k and not k.startswith("feature:"):
            parts.add(k.split(":", 1)[1])
    return parts


def _perf_bad(runs: list[dict], policy: dict) -> tuple[bool, bool]:
    """(every run misses, some run misses) over the PERF_RATIO lines of the given head PASS records."""
    miss: list[bool] = []
    for r in runs:
        lines = _perf_ratios(r.get("log", ""))
        if not lines:
            continue
        bad = False
        for ln in lines:
            m = ln["metric"].lower()
            if "ttft" in m or "latency" in m:
                bad = bad or ln["ratio"] > policy["perf"]["ttft_max"]
            else:
                bad = bad or ln["ratio"] < policy["perf"]["decode_min"]
        miss.append(bad)
    if not miss:
        return False, False
    return all(miss), any(miss)


def _fix_proof(kclaim: list[dict]) -> bool:
    """Plan.md section 17 CW1: a `proof: fix` claim case whose valid base record FAILs with >= 1 FAIL_ITEM and whose
    head record is a fresh PASS (same def hash when both carry one)."""
    for c in kclaim:
        if c.get("proof") != "fix":
            continue
        st, last = _state(c)
        b = _base_latest(c)
        if st != "pass" or b is None or b.get("outcome") != "FAIL" or not b.get("integrity", True):
            continue
        if not _FAIL_ITEM.search(b.get("log", "")):
            continue
        hd, bd = last.get("def_hash"), b.get("def_hash")
        if hd and bd and hd != bd:
            continue
        return True
    return False


def _parity(case: dict, last: dict, bases: list[dict], force_weak: bool = False) -> tuple[str, list[str]]:
    """Head-vs-base parity from the two logs: ('ok'|'regressed'|'unrun', flags). `force_weak`: fix proof, text rule."""
    flags: list[str] = []
    hlog = last.get("log", "")
    heads = {m.group(1): (m.group(2), m.group(3) or "bytes") for m in _PARITY_HEAD.finditer(hlog)}
    if not heads:
        return "ok", flags
    texts = {m.group(1): (m.group(2) == "0" and m.group(3) == "0") for m in _PARITY_TEXT.finditer(hlog)}
    base_d: dict[str, list[str]] = {}
    for b in bases:
        for m in _PARITY_BASE.finditer(b.get("log", "")):
            base_d.setdefault(m.group(1), []).append(m.group(3))
    verdict = "ok"
    for pid, (dig, kind) in heads.items():
        if kind == "text" and "digest=text" not in flags:
            flags.append("digest=text")
        ds = base_d.get(pid)
        if not ds and not force_weak:
            return "unrun", flags
        if not force_weak and len(set(ds)) == 1:  # stable base: strong rule
            if dig != ds[0]:
                verdict = "regressed"
        else:  # unstable base: weak rule, text checks only
            if not force_weak and "parity=weak" not in flags:
                flags.append("parity=weak")
            if pid not in texts:
                return "unrun", flags
            if not texts[pid]:
                verdict = "regressed"
    return verdict, flags


def _eval_regression_case(case: dict, key: str, ex: dict, policy: dict) -> tuple[str, list[str], str]:
    """-> (REGRESSED|UNRUN|INCONCLUSIVE|PRE-EXISTING|PASS, flags, unrun_reason)."""
    st, last = _state(case)
    if st in ("unrun", "integrity"):
        return "UNRUN", [], "unrun"
    if st == "inconclusive":
        return "INCONCLUSIVE", [], ""
    b = _base_latest(case)
    if st == "fail":
        if _pre_existing(case):
            return "PRE-EXISTING", [], ""
        if b is None or b.get("outcome") not in ("PASS", "FAIL") or not b.get("integrity", True):
            return "UNRUN", [], "unrun"
        return "REGRESSED", [], ""
    # head PASS
    log = last.get("log", "")
    if key in _REACH_UNFORCED.findall(log):
        return "UNRUN", [], "unforced"
    if key in _REACH_UNTRACE.findall(log):
        return "UNRUN", [], "untraceable"
    flags: list[str] = []
    if key not in _REACH_OK.findall(log):
        kinds = _count_kinds(policy)
        if key in _REACH_STATIC.findall(log):
            kind = "static"
        elif key in _REACH_EXERCISED.findall(log):
            kind = "exercised"
        else:
            return "UNRUN", [], "unrun"
        if kind not in kinds:
            return "UNRUN", [], "reach-" + kind
        flags.append("reach=" + kind)
    bstim = _base_stim_failed(b)
    if bstim is None and (b is None or b.get("outcome") != "PASS" or not b.get("integrity", True)):
        return "UNRUN", [], "unrun"
    if bstim:  # RT-15: a base failure of one stimulus only unruns the keys that stimulus drives
        ent = _registry_entry(key)
        if ent is None or set(ent.get("stim") or []) & bstim:
            return "UNRUN", [], "base-stim-failed"
    bases = [r for r in case.get("base_runs") or []
             if r.get("integrity", True) and (r.get("outcome") == "PASS" or _base_stim_failed(r) is not None)]
    pv, pf = _parity(case, last, bases, force_weak=ex["parity"] == "fix")
    flags += pf
    base_toks: dict[str, set] = {}
    for r in bases:
        for pid, n in _PROMPT_TOKENS.findall(r.get("log", "")):
            base_toks.setdefault(pid, set()).add(n)
    for pid, n in _PROMPT_TOKENS.findall(log):
        if pid in base_toks and n not in base_toks[pid] and "prompt-tokens=changed:" + pid not in flags:
            flags.append("prompt-tokens=changed:" + pid)
    if ex["parity"] == "fix":
        flags.append("parity=fix")
    if pv == "regressed":
        return "REGRESSED", flags, ""
    if pv == "unrun":
        return "UNRUN", flags, "unrun"
    if not ex["perf"]:
        heads = [r for r in case.get("head_runs") or []
                 if r.get("fresh") and r.get("outcome") == "PASS" and r.get("integrity", True)][-2:]
        every, some = _perf_bad(heads, policy)
        if every:
            return "REGRESSED", flags, ""
        if some:
            flags.append("perf=noisy")
    return "PASS", flags, ""


# ---------------------------------------------------------------- score


def _tier_weight(case: dict, policy: dict) -> int:
    t = str(case.get("tier", "tier1"))
    t = {"smoke": "tier0", "full": "tier1"}.get(t, t)
    return policy["weights"].get(t, policy["weights"]["tier1"])


def _dedup(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


UNPROVEN_ST = ("unrun", "inconclusive", "integrity")
FAIL_WORDS = ("REQUEST-CHANGES", "REJECT")
ULT_CODES = {"unrun": "ult-unrun", "base-missing": "ult-base-missing", "partial": "ult-partial",
             "unattributable": "ult-unattributable", "untrusted": "ult-untrusted",
             "record-integrity": "ult-record-integrity"}
REMEDY = {
    "worktree-missing": "re-run R0 intake (pr_review.py intake) at the recorded head",
    "worktree-dirty": "re-run R0 intake at the recorded head (clean worktree)",
    "head-moved": "re-run R0 intake at the recorded head",
    "stage-check": "re-run that stage's check until it passes",
    "judge-missing": "run `review_score.py <task> --judge-list`, the option pipeline (T1), then `decide.py record`",
    "ult-base-missing": "run `validation_status.py repo-ult <task> --at-base`",
    "rv-fixed-unverified-remedy": "re-run R3 at the fix head with the named `RV-FIXED: <RV-k> commit=<sha12> "
                                  "evidence=<file:line>` line, then re-score",
}


def remedy_of(reason: str) -> str:
    return REMEDY.get(reason.split(":", 1)[0], "re-run the stage that produces it")


def score(inputs: dict, policy: dict) -> dict:
    cases = inputs.get("cases") or []
    claims = inputs.get("claims") or []
    kinds_of: dict[str, set] = {}
    for cl in claims:
        for k in cl.get("keys") or []:
            kinds_of.setdefault(k, set()).add(cl.get("kind", "change"))
    claim_cases = [c for c in cases if c.get("role", "claim") == "claim"]
    reg_cases = [c for c in cases if c.get("role") == "regression"]
    required = list(inputs.get("required_paths") or [])
    challenges = [c for c in inputs.get("challenges") or [] if c.get("confirmed")]
    zeroed = {c.get("case") for c in challenges if c.get("category") in ("test-cannot-fail", "garbage-pass")}
    attempt = int(inputs.get("attempt") or 1)
    judgements = inputs.get("judgements") or {}

    # ---- key status (R): items are OK, DEFECT, UNPROVEN, NOISE (plan.md 2.1)
    reach_out: list[dict] = []
    status_of: dict[str, str] = {}
    noise: list[dict] = []
    unproven: list[dict] = []
    judged: list[dict] = []
    den = ok_a = ok_o = 0
    judged_static = False
    for item in inputs.get("reach") or []:
        key = item["key"]
        if item.get("kept", True) is not True:
            noise.append({"item": key, "rule": "N1"})
            continue
        kcases = [c for c in reg_cases if key in (c.get("keys") or [])]
        kclaim = [c for c in claim_cases if key in (c.get("keys") or [])]
        at_base = bool(item.get("at_base", True))  # existence at base is a mechanical fact (pr_impact.key_at_base)
        # fix proof (plan.md section 17 CW1): the only relief a claim buys, never den or perf
        ex = {"parity": "fix" if (kinds_of.get(key, set()) & {"fix", "change"} and _fix_proof(kclaim)) else None,
              "perf": False}
        flags: list[str] = []
        reason = ""
        new_untested = False
        if not at_base:
            status = "NEW"
            new_untested = not kclaim
        elif not kcases:
            status, reason = "UNRUN", item.get("unrun_reason", "unrun")
        else:
            sts = []
            for c in kcases:
                s, f, r = _eval_regression_case(c, key, ex, policy)
                sts.append(s)
                flags += [x for x in f if x not in flags]
                if s == "UNRUN" and not reason:
                    reason = r
            if "REGRESSED" in sts:
                status = "REGRESSED"
            elif "UNRUN" in sts:
                status = "UNRUN"
                if reason == "unrun" and item.get("unrun_reason"):
                    reason = item["unrun_reason"]
            elif "INCONCLUSIVE" in sts:
                status = "INCONCLUSIVE"
            elif all(s == "PRE-EXISTING" for s in sts):
                status = "PRE-EXISTING"
            else:
                status = "PASS"
        status_of[key] = status
        cls = item.get("cls") or "direct"
        j = judgements.get(key) if isinstance(judgements.get(key), dict) else None
        eff = (j or {}).get("effective")
        disp = "ok"
        if status == "PRE-EXISTING":
            disp = "pre-existing"
        elif status == "PASS":
            den += 1
            ok_a += 1
            ok_o += 1
        elif status == "REGRESSED":
            den += 1
            disp = "defect"
        elif status == "NEW" and not new_untested:
            pass
        else:
            ureason = reason or ("new-key-untested" if status == "NEW" else "inconclusive")
            if eff == "unrelated" and cls == "shared":
                disp = "noise"
                noise.append({"item": key, "rule": (j or {}).get("d_id") or "N4"})
            elif eff == "static-accept":
                disp = "static-accept"
                judged_static = True
            else:
                disp = "unproven"
                if status != "NEW":  # a NEW key is outside R's denominator (pr-review-pipeline.md)
                    den += 1
                    ok_o += 1
                unproven.append({"item": key, "reason": ureason, "class": cls, "judgement": eff})
            if j:
                judged.append({"item": key, "d_id": j.get("d_id"), "pr_id": j.get("pr_id"), "chosen": eff,
                               "scout": j.get("scout"), "reviewers": j.get("reviewers") or [],
                               "overridden": j.get("overridden")})
        reach_out.append({
            "key": key, "status": status, "unrun_reason": reason if status == "UNRUN" else "",
            "at_base": at_base, "new_untested": new_untested, "registry": item.get("registry"),
            "model": item.get("model") or key.split(":", 1)[0],
            "gguf": item.get("gguf"), "profile": item.get("profile"),
            "platform_sensitive": bool(item.get("platform_sensitive")),
            "quant_sensitive": item.get("quant_sensitive") or [],
            "flags": flags, "cases": [c["id"] for c in kcases + kclaim],
            "evidence": [str(r.get("artifact")) for c in kcases for r in (c.get("head_runs") or [])[-1:]
                         if r.get("artifact")],
            "cls": cls, "disposition": disp, "judgement": eff,
            "evidence_files": list(item.get("evidence_files") or []),
            "rtr_added": bool(item.get("rtr_added")),
        })

    # ---- findings -> C (RV-5 escalation first, RT-9)
    findings = []
    adds = inputs.get("reach_adds") or []
    for f in inputs.get("findings") or []:
        f = dict(f)
        if (f.get("rv") == "RV-5" and f.get("sev") == "HIGH"
                and any(a.get("rv") == "RV-5" and a.get("loc") and a.get("loc") == f.get("loc")
                        and status_of.get(a.get("key")) == "REGRESSED" for a in adds)):
            f["sev"], f["escalated"] = "BLOCK", "escalated from HIGH"
        findings.append(f)
    cat_sum: dict[str, int] = {}
    low = 0
    for f in findings:
        pen = policy["penalty"].get(f["sev"], 0)
        if f["sev"] == "LOW":
            low += pen
            continue
        cat = policy["rv_category"].get(f.get("rv"), "hygiene")
        cat_sum[cat] = cat_sum.get(cat, 0) + pen
    pen_total = sum(min(policy["category_caps"].get(cat, 25), s) for cat, s in cat_sum.items())
    pen_total += min(policy["low_cap"], low)
    C = max(0.0, 100.0 - pen_total)
    if any(f["sev"] in ("HIGH", "BLOCK") and f.get("rv") in policy["invariant_rows"] for f in findings):
        C = min(C, float(policy["invariant_cap"]))
    n_block = sum(1 for f in findings if f["sev"] == "BLOCK")

    # ---- T (two evaluations: optimistic counts an unproven claim case as a pass)
    Tcases = [c for c in claim_cases if not _pre_existing(c)]
    declared = inputs.get("claims_declared")
    declared = len(claims) if declared is None else int(declared)
    t_vacuous = not Tcases and declared == 0

    def t_calc(opt: bool) -> tuple[float, set]:
        pp = {p for p in required for c in Tcases
              if p in _case_parts(c) and c["id"] not in zeroed
              and (_state(c)[0] == "pass" or (opt and _state(c)[0] in UNPROVEN_ST))}
        if opt:
            pp |= {p for p in required if not any(p in _case_parts(c) for c in Tcases)}
        if not Tcases:
            return (100.0 if (t_vacuous or opt) else 0.0), pp
        num = wsum = 0.0
        for c in Tcases:
            st, last = _state(c)
            pend = opt and st in UNPROVEN_ST
            if c.get("perf"):
                pts = _PERF_POINT.findall((last or {}).get("log", "")) if last else []
                wp = policy["weights"]["perf_point"]
                if pts:
                    n = len(pts)
                    good = sum(1 for _, okv in pts if okv == "1") if st in ("pass", "fail") else 0
                else:
                    n = int(c.get("perf_points", 1))
                    good = n if st == "pass" else 0
                if pend:
                    good = n
                if c["id"] in zeroed:
                    good = 0
                wsum += wp * n
                num += wp * good
            else:
                w = _tier_weight(c, policy)
                wsum += w
                if (st == "pass" or pend) and c["id"] not in zeroed:
                    num += w
        T = 100.0 * num / wsum
        if required:
            T *= len(pp) / len(required)
        return T, pp

    _, part_pass = t_calc(False)

    # ---- D
    D = 0
    for ch in challenges:
        if ch.get("category") in policy["redteam_d_categories"]:
            D += policy["redteam_deduction"].get(ch.get("sev"), 0)
    D = min(policy["redteam_cap"], D)

    # ---- hard fails (proven only)
    hard: list[str] = []
    if n_block:
        hard.append("block-finding")
    if any(c.get("tier") in ("tier0", "smoke") and _state(c)[0] == "fail" and not _pre_existing(c)
           for c in claim_cases):
        hard.append("tier0-fail")
    for p in required:
        pc = [c for c in Tcases if p in _case_parts(c)]
        if pc and all(_state(c)[0] in ("pass", "fail") for c in pc) and p not in part_pass:
            hard.append("required-path-no-pass")
            break
    if any(s == "REGRESSED" for s in status_of.values()):
        hard.append("regression")
    if inputs.get("harness_touched"):
        hard.append("harness-touched")  # the PR cannot grade itself (R-E): the grader is the trusted copy
    import repo_ult
    ult = inputs.get("ult") or {}
    uh, ub = ult.get("head", "missing"), ult.get("base", "missing")
    new_failures: list[str] = []
    stage_status: dict[str, str] = {}
    if (uh != "missing" and not ult.get("head_rec_ok", True)) or \
            (ub != "missing" and not ult.get("base_rec_ok", True)):
        ult_status = "record-integrity"  # first step: any counted record whose head/tree is not pinned
    elif not ult.get("head_trusted", True) or not ult.get("base_trusted", True):
        ult_status = "untrusted"  # run-level override or edited outcome: no stage is judged (re-plan t87)
    elif uh == "green":
        ult_status = "green"
        stage_status = {s: "green" for s in repo_ult.STAGE_NAMES}
    else:
        absent = {"result": "not-run", "reason": "absent", "failed": []}
        hst, bst = ult.get("head_stages") or {}, ult.get("base_stages") or {}

        def _attr(st: dict) -> bool:
            return (st.get("result") == "fail" and bool(st.get("failed"))
                    and not str(st.get("reason") or "").startswith("build-exit:"))

        for s in dict.fromkeys([*repo_ult.STAGE_NAMES, *hst]):  # a missing stage is absent -> unrun
            H, B = hst.get(s) or absent, bst.get(s) or absent
            hf_set = {tuple(x) for x in H.get("failed") or []}
            bf_set = {tuple(x) for x in B.get("failed") or []}
            if H.get("result") == "pass":
                stage_status[s] = "green"
            elif H.get("result") != "fail":
                stage_status[s] = "unrun"
            elif ub == "missing" or B.get("result") not in ("pass", "fail"):
                stage_status[s] = "base-missing"
            elif _attr(H):
                if B.get("result") == "fail" and hf_set <= bf_set:
                    cn = H.get("counts") or {}
                    complete = int(cn.get("selected") or 0) > 0 and int(cn.get("missing") or 0) == 0
                    stage_status[s] = "pre-existing" if complete else "partial"
                else:
                    stage_status[s] = "red"
                    new_failures += ["%s %s::%s" % (s, b, n) for b, n in sorted(hf_set - bf_set)]
            elif B.get("result") == "fail" and not _attr(B):
                stage_status[s] = "unattributable"
            else:
                stage_status[s] = "red"
                new_failures.append("%s %s" % (s, H.get("reason") or "fail"))
        present = set(stage_status.values())
        if present == {"green"}:  # head outcome not green but every stage passes: unknown, never a pass
            stage_status = {s: "unrun" for s in stage_status}
            present = {"unrun"}
        ult_status = next(x for x in ("red", "unrun", "base-missing", "partial", "unattributable", "pre-existing",
                                      "green")
                          if x in present)
    if ult_status == "red":
        hard.append("ult-red")
    # unproven ULT stages: a stage the PR cannot affect is NOISE N3 (plan.md 2.1); red and green stay as they are
    rel = ult.get("relevant") or {}
    ult_codes: dict[str, str] = {}
    if ult_status in ("untrusted", "record-integrity"):
        ult_codes = {s: ULT_CODES[ult_status] for s in repo_ult.STAGE_NAMES}
    else:
        ult_codes = {s: ULT_CODES[v] for s, v in stage_status.items() if v in ULT_CODES}
    ult_base_missing = False
    for s, code in ult_codes.items():
        if rel.get(s, True) is False:
            noise.append({"item": "ult:" + s, "rule": "N3"})
            continue
        unproven.append({"item": "ult:" + s, "reason": code, "class": "ult", "judgement": None})
        ult_base_missing = ult_base_missing or code == "ult-base-missing"
    hard = [h for h in HARD_ORDER if h in hard]

    # ---- remaining unproven items (claims, parts, T, base keys)
    for c in Tcases:
        st = _state(c)[0]
        if st in UNPROVEN_ST:
            unproven.append({"item": c["id"], "class": "claim", "judgement": None,
                             "reason": {"unrun": "claim-unrun", "inconclusive": "claim-inconclusive",
                                        "integrity": "claim-record-integrity"}[st]})
    for p in required:
        if not any(p in _case_parts(c) for c in Tcases):
            unproven.append({"item": "part:" + p, "reason": "part-unrun", "class": "claim", "judgement": None})
    if not Tcases and declared > 0:
        unproven.append({"item": "T", "reason": "t-undefined", "class": "claim", "judgement": None})
    notes = [str(n) for n in inputs.get("integrity_notes") or []]  # producer check failed (FIX5 Goal 7)
    if notes:
        unproven.append({"item": "base-keys", "reason": "base-keys-untrusted", "class": "record", "judgement": None})
    gaps = [str(g) for g in inputs.get("harness_gaps") or []]  # open rows of <task>/harness-gaps.md (informational)

    # ---- two evaluations and the word rules (marks and penalties are user-fixed)
    marks = policy["marks"]
    weak = any("parity=weak" in r["flags"] or "parity=fix" in r["flags"] for r in reach_out)

    def evaluate(opt: bool) -> dict:
        Tv, _ = t_calc(opt)
        Rv = 100.0 * (ok_o if opt else ok_a) / den if den else 100.0
        Fv = max(0.0, min(policy["f_weights"]["C"] * C + policy["f_weights"]["T"] * Tv - D, Rv))
        misses = [n for n, bad in (("C", C < marks["C"]), ("T", Tv < marks["T"]), ("F", Fv < marks["F"]),
                                   ("R", Rv < marks["R"])) if bad]
        if hard:
            word = "REJECT" if (n_block >= policy["reject_block_count"] or Fv < policy["reject_f_below"]) \
                else "REQUEST-CHANGES"
        elif misses:
            word = "REJECT" if Fv < policy["reject_f_below"] else "REQUEST-CHANGES"
        elif not opt and unproven:
            word = "REQUEST-CHANGES"
        elif (not findings and D == 0 and ult_status != "pre-existing" and not weak
              and not judged_static and not t_vacuous):
            word = "APPROVE"
        else:
            word = "APPROVE-WITH-NITS"
        return {"T": Tv, "R": Rv, "F": Fv, "verdict": word, "misses": misses}

    opt, act = evaluate(True), evaluate(False)
    if opt["verdict"] in FAIL_WORDS:
        status, basis, pick, verdict = "FAIL", "defect", opt, opt["verdict"]
    elif act["verdict"] in FAIL_WORDS:
        status, basis, pick, verdict = "FAIL", "unproven", act, "REQUEST-CHANGES"  # nothing proven broken: never REJECT
    else:
        status, basis, pick, verdict = "PASS", None, act, act["verdict"]

    # ---- fix round (plan.md 10.4): mechanical `fixed` rule; PASS needs an empty open_after_fix (RTR-1)
    fix = inputs.get("fix") if isinstance(inputs.get("fix"), dict) else None
    fixed_out: list[dict] = []
    open_after: list[str] = []
    rv_pending: list[dict] = []
    round_n = 1
    if fix:
        defect_ids = set(hard) | {"%s<mark" % m for m in opt["misses"]}
        round_n = len(fix.get("rounds") or []) + 1
        rv_fixed = fix.get("rv_fixed") or {}
        seen: set = set()
        for rd in reversed(fix.get("rounds") or []):  # latest round holding the item names its commits
            for it in reversed(rd.get("items") or []):  # reversed twice (here + below): items keep their order
                iid, kind, ref = str(it.get("id")), it.get("kind"), str(it.get("ref") or "")
                if (kind, iid) in seen:
                    continue
                seen.add((kind, iid))
                evidence = ""
                def _raw(prefix: str) -> str:
                    return iid[len(prefix):] if iid.startswith(prefix) else iid

                if kind == "finding":
                    base = iid.split("#")[0]  # `RV-k#n` is the n-th finding of rule RV-k
                    rvf = rv_fixed.get(base) or {}
                    gone = not any(f.get("rv") == base for f in findings)
                    ok = gone and bool(rvf.get("ok"))
                    evidence = str(rvf.get("evidence") or "")
                    if gone and not ok:  # plan.md 10.4: gone but RV-FIXED missing/unverified -> remediable, not open
                        if not any(p_["rv"] == base for p_ in rv_pending):
                            rv_pending.append({"rv": base, "why": rvf.get("why") or "missing",
                                               "commits": list(rd.get("commits") or [])})
                        continue
                elif kind == "case":
                    raw = _raw("case:")
                    ok = any(c["id"] == raw and _state(c)[0] == "pass" for c in cases)
                elif kind == "key":
                    raw = _raw("key:")
                    ok = status_of.get(raw) != "REGRESSED" and not any(u["item"] == raw for u in unproven)
                elif kind == "ult":
                    if ref:
                        stage = ref.split()[0] if ref.split() else ref
                        ok = (not any(nf == ref for nf in new_failures)
                              and not any(u["item"] == "ult:" + stage for u in unproven))
                    else:
                        stage = iid[4:] if iid.startswith("ult:") else iid
                        ok = not any(nf == iid or nf == stage or nf.startswith(stage + " ") or nf.startswith(iid + " ")
                                     for nf in new_failures)
                elif kind == "hard":
                    raw = _raw("hard:")
                    if raw.startswith("open-after-fix:"):
                        continue  # restates open items; never a separate item
                    ok = raw not in defect_ids
                else:  # unproven
                    raw = _raw("unproven:")
                    ok = not any(u["item"] == raw for u in unproven)
                if ok:
                    fixed_out.append({"item": iid, "round": rd.get("n"), "commits": list(rd.get("commits") or []),
                                      "evidence": evidence})
                else:
                    open_after.append(iid)
        fixed_out.reverse()
        open_after.reverse()
        if "harness-touched" in hard:
            open_after.append("harness-touched")
    if fix and open_after and (status == "PASS" or basis == "unproven"):  # plan.md 10.4: FAIL at every round
        status, basis, pick, verdict = "FAIL", "open-after-fix", act, "REQUEST-CHANGES"  # never a silent PASS
    if fix and fix.get("grader_ok") is False:
        inputs = dict(inputs, not_scored=list(inputs.get("not_scored") or []) + ["grader-changed"])

    # ---- remediable reasons: NOT-SCORED once, then a fail-safe verdict (plan.md 2.4)
    rem = [str(x) for x in inputs.get("not_scored") or []]
    rem += ["stage-check:" + s for s in inputs.get("stage_failures") or []]
    rem += ["rv-fixed-unverified-remedy:" + p_["rv"] for p_ in rv_pending]
    rem += ["judge-missing:%s" % u["item"] for u in unproven
            if u["class"] in ("direct", "shared") and u["item"] not in judgements]
    if ult_base_missing:
        rem.append("ult-base-missing")
    rem = _dedup(rem)
    not_scored: list[str] = []
    if rem and basis not in ("defect", "open-after-fix"):  # RTR-1: an open fix item is FAIL at every round
        if attempt <= 1:
            status, verdict, basis = "NOT-SCORED", None, None
            not_scored = rem
        else:
            status, basis, pick, verdict = "FAIL", "unproven", act, "REQUEST-CHANGES"
            for r_ in rem:
                if not r_.startswith("judge-missing:") and not any(u["reason"] == r_ for u in unproven):
                    unproven.append({"item": r_, "reason": r_, "class": "remediable", "judgement": None})

    defects = list(hard) + ["%s<mark" % m for m in opt["misses"]]
    if basis == "open-after-fix":
        defects += ["open-after-fix:%s" % i_ for i_ in open_after]
    remedies = []
    for r_ in not_scored:
        if r_ == "grader-changed":
            fx = fix or {}
            remedies.append({"reason": r_, "remedy": "git -C %s checkout -- %s; re-score" % (
                fx.get("root") or ".", " ".join(fx.get("grader_changed") or []) or "<changed grader files>")})
        elif r_.startswith("rv-fixed-unverified-remedy:"):
            rv_k = r_.split(":", 1)[1]
            pe = next((p_ for p_ in rv_pending if p_["rv"] == rv_k), {})
            shas = ",".join(str(c_)[:12] for c_ in pe.get("commits") or [])
            remedies.append({"reason": r_, "remedy": (
                "re-run R3 (check fix-round pass, CHECK-MODE: review %s) at the fix head; its head section must carry "
                "the line RV-FIXED: %s commit=<sha12 of one of: %s> evidence=<file:line in that commit's diff> "
                "(now: %s); then re-score" % (str(inputs.get("head_sha") or "")[:12], rv_k, shas,
                                              pe.get("why") or "missing"))})
        else:
            remedies.append({"reason": r_, "remedy": remedy_of(r_)})
    flags_out = (["judged=static"] if judged_static else []) + (["T=vacuous"] if t_vacuous else [])
    return {
        "schema": SCHEMA, "head_sha": inputs.get("head_sha"), "merge_base": inputs.get("merge_base"),
        "C": round(C, 2), "T": round(pick["T"], 2), "R": round(pick["R"], 2), "D": round(float(D), 2),
        "F": round(pick["F"], 2),
        "T_defined": bool(Tcases),
        "marks": dict(marks), "hard_fails": hard, "status": status, "verdict": verdict, "fail_basis": basis,
        "defects": defects if status == "FAIL" else [],
        "unproven": unproven if status in ("FAIL", "NOT-SCORED") else [],
        "noise": noise, "judged": judged, "not_scored": not_scored,
        "remedy": remedies, "attempt": attempt,
        "round": round_n,
        "original_head_sha": (fix or {}).get("original_head_sha") or inputs.get("head_sha"),
        "fixed": fixed_out, "open_after_fix": open_after, "rv_pending": rv_pending, "max_rounds": (fix or {}).get("max_rounds"),
        "publish": (fix or {}).get("publish"),
        "flags": flags_out,
        "evaluations": {"optimistic": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in opt.items()},
                        "actual": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in act.items()}},
        "reach": reach_out, "findings": findings, "integrity_notes": notes, "harness_gaps": gaps,
        "ult": {"head": uh, "base": ub, "status": ult_status, "stages": stage_status,
                "new_failures": new_failures if ult_status == "red" else []},
        "claim_cases": [{"id": c["id"], "tier": c.get("tier"), "state": _state(c)[0],
                         "pre_existing": _pre_existing(c)} for c in claim_cases],
    }


def verdict_line(res: dict) -> str:
    head = str(res.get("head_sha") or "")[:12]
    line = "REVIEW-VERDICT %s %s basis=%s head=%s post-fix=%d original=%s" % (
        res["status"], res.get("verdict") or "none", res.get("fail_basis") or "none", head,
        max(int(res.get("round") or 1) - 1, 0), str(res.get("original_head_sha") or head)[:12])
    if res.get("open_after_fix"):
        line += " open=%d" % len(res["open_after_fix"])
    if (res.get("publish") or {}).get("state") == "failed":
        line += " publish=failed"
    return line


def golden_line(tag: str, res: dict) -> str:
    return ("REVIEW_SCORE %s C=%.2f T=%.2f R=%.2f D=%.2f F=%.2f verdict=%s status=%s basis=%s hard=%s" % (
        tag, res["C"], res["T"], res["R"], res["D"], res["F"], res["verdict"] or "none", res["status"],
        res.get("fail_basis") or "none", ",".join(res["hard_fails"]) or "none"))


# ---------------------------------------------------------------- git / stage helpers (all via run_allowed)


def _run(argv: list[str]):
    import pr_review
    r = pr_review.run_allowed(argv)
    if isinstance(r, str):
        return 0, r
    return getattr(r, "returncode", 0), getattr(r, "stdout", "") or ""


def worktree_problem(c1: dict) -> str | None:
    wt = c1.get("worktree")
    if not wt or not Path(wt).is_dir():
        return "worktree-missing"
    import pr_review  # harness runtime files a run writes into the worktree are skipped (STATUS_PATHSPEC)
    # attribute-neutral (plan.md D8 (2b)): a clean filter or eol rule must not hide a rewrite of a tracked file
    rc, out = _run(["git", "-C", wt, "-c", "attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904",
                    "-c", "core.autocrlf=false", "status", "--porcelain", *pr_review.STATUS_PATHSPEC])
    if rc != 0 or out.strip():
        return "worktree-dirty"
    rc, out = _run(["git", "-C", wt, "rev-parse", "HEAD"])
    if rc != 0 or out.strip() != c1.get("head_sha"):
        return "head-moved"
    return None


STAGE_CHECKS = (("R0", "intake-check"), ("R1", "scope-check"), ("R1b", "impact-check"), ("R2", "testset-check"),
                ("R3", "rv-check"), ("R4", "runs-check"), ("R5", "redteam-check"))


def stage_failures(task_dir: Path, final: bool) -> list[str]:
    bad = []
    declined = False
    try:  # a declined run (R0b) skips R4 and R5: no run was allowed, the unrun claim cases are unproven
        import pr_preflight
        head = str((_read_json(Path(task_dir) / "pr-intake.json") or {}).get("head_sha") or "")
        declined = pr_preflight._confirm_state(Path(task_dir), head) == "declined"
    except Exception:  # noqa: BLE001
        declined = False
    for stage, sub in STAGE_CHECKS:
        if stage == "R5" and not final:
            continue
        if declined and stage in ("R4", "R5"):
            continue
        script, cmd = ("pr_impact.py", "check") if sub == "impact-check" else ("pr_review.py", sub)
        argv = ["python", str(TRUSTED_ROOT / ".laiath" / "scripts" / script), cmd, str(task_dir)]
        try:
            rc, _ = _run(argv)
        except Exception:
            rc = 1
        if rc != 0:
            bad.append(stage)
    return bad


# ---------------------------------------------------------------- file parsers (C6, C7)

_FINDING = re.compile(r"^\s*(?:[-*]\s*)?FINDING\s+(BLOCK|HIGH|MED|LOW)\s+(\S+)\s+(RV-\d+)\b(.*)$")
_REACH_ADD = re.compile(r"^\s*(?:[-*]\s*)?REACH-ADD\s+(\S+)\s+(RV-\d+)\b(?:[ \t]+(\S+))?")
_CONFIRMED = re.compile(r"^\s*(?:[-*]\s*)?RTR-CONFIRMED\s+(RTR-\d+)(?:\s+(BLOCK|HIGH|MED))?")
_CHALLENGE = re.compile(
    r"^\s*(?:[-*]\s*)?CHALLENGE\s+(\S+)\s+(BLOCK|HIGH|MED)\s+(RTR-\d+)\s*\|(.*)$")
_HEADING = re.compile(r"^##\s+pr-review\s+([0-9a-fA-F]{12,40})\s*$")


def review_section(text: str, head: str) -> list[str]:
    """Lines under `## pr-review <head_sha>` only (C6, RT-11); other heads and other sections are ignored."""
    out: list[str] = []
    inside = False
    for ln in (text or "").splitlines():
        if ln.startswith("## "):
            m = _HEADING.match(ln.rstrip())
            inside = bool(m) and bool(head) and (m.group(1).lower().startswith(head.lower())
                                                 or head.lower().startswith(m.group(1).lower()))
            continue
        if inside:
            out.append(ln)
    return out


def parse_findings(lines: list[str]) -> tuple[list[dict], list[dict], dict]:
    findings, adds, confirmed = [], [], {}
    for ln in lines:
        m = _FINDING.match(ln)
        if m:
            findings.append({"sev": m.group(1), "loc": m.group(2), "rv": m.group(3), "text": m.group(4).strip()})
            continue
        m = _REACH_ADD.match(ln)
        if m:
            adds.append({"key": m.group(1), "rv": m.group(2), "loc": m.group(3)})
            continue
        m = _CONFIRMED.match(ln)
        if m:
            confirmed[m.group(1)] = m.group(2)
    return findings, adds, confirmed


def parse_challenges(text: str, confirmed: dict, case_ids: list[str]) -> list[dict]:
    out = []
    for ln in (text or "").splitlines():
        m = _CHALLENGE.match(ln)
        if not m:
            continue
        cid = m.group(3)
        body = m.group(4)
        case = next((c for c in case_ids if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(c), body)), None)
        out.append({"id": cid, "category": m.group(1), "sev": confirmed.get(cid) or m.group(2),
                    "confirmed": cid in confirmed, "case": case})
    return out


# ---------------------------------------------------------------- loader


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tier_of(case: dict) -> str:
    t = str(case.get("tier", "tier1"))
    return {"smoke": "tier0", "full": "tier1"}.get(t, t)


def base_key_problems(task_dir) -> list[str]:
    """Producer check (FIX5 Goal 7): base_keys / registry_changes are trusted only while pr_impact re-derives them."""
    import pr_impact
    return [f"{code}: {text}" for code, text in pr_impact.check_findings(task_dir)
            if code in ("base-keys-mismatch", "registry-key-pruned")]


def _ev_files(ev) -> list[str]:
    """File parts of an impact evidence value (`file:line` string or a list of them)."""
    vals = [ev] if isinstance(ev, str) else [x for x in (ev or []) if isinstance(x, str)]
    return [re.sub(r":\d+$", "", v) for v in vals if v]


def _stage_counts(st: dict) -> dict:
    """Record stage `counts` (the stages dict, docs/harness/repo-wide-ult-gate.md ## Record) as ints; absent -> selected 0 = not complete."""
    cn = st.get("counts") if isinstance(st.get("counts"), dict) else {}
    out = {}
    for k in ("selected", "missing"):
        try:
            out[k] = int(cn.get(k) or 0)
        except (TypeError, ValueError):
            out[k] = 0
    return out


def open_gap_ids(task_dir: Path) -> list[str]:
    """Ids of the rows whose derived state is OPEN in <task>/harness-gaps.md (gap_record's own parser and `derive`, by import);
    closed, blocked and administrative rows are not open."""
    import gap_record
    p = Path(task_dir) / gap_record.FILENAME
    if not p.is_file():
        return []
    _head, rows = gap_record.row_table(p.read_text(encoding="utf-8").split("\n"))
    return [r["id"] for r in gap_record.derive(rows) if r["state"] == "OPEN"]


def ult_relevance(c1: dict) -> dict:
    """Which repo-ULT stages the PR can affect (from the intake file list)."""
    files = [str(f) for f in c1.get("files") or []]
    return {"t1": any(f.startswith(("laiath/", "workloads/")) and not f.endswith(".md") for f in files),
            "kult": bool(c1.get("kernel_touched")) or any(f.startswith("laiath/crates/laiath-kernels/")
                                                            for f in files)}


def reach_items(task_dir: Path, reach_doc: dict, impact_doc: dict, challenges: list, claimed) -> list[dict]:
    """Merge reach.json + impact.json items into one entry per key and set the relevance class (plan.md 2.1):
    direct = claimed (D1), new at head (D2), registry change (D3), REACH-ADD (D4); else shared."""
    import pr_impact
    impact = {i.get("key"): i for i in impact_doc.get("items") or []}
    reg_change = {f"feature:{c.get('feature_id')}": c.get("change")
                  for c in impact_doc.get("registry_changes") or [] if isinstance(c, dict)}
    reach: list[dict] = []
    seen: dict = {}
    for it in reach_doc.get("items") or []:
        if it.get("key") in seen:  # one key per entry: a detector item + a REACH-ADD of the same key (add_reach appends)
            prev = seen[it.get("key")]
            prev["kept"] = prev["kept"] or it.get("kept") is True
            prev["claimed"] = prev["claimed"] or bool(it.get("claimed"))
            if str(it.get("source") or "").startswith(("rv:", "redteam:")):
                prev["added_source"] = it["source"]
            prev["evidence_files"] = sorted(set(prev["evidence_files"]) | set(_ev_files(it.get("evidence"))))
            continue
        im = impact.get(it.get("key"), {})
        reach.append({"key": it.get("key"), "claimed": bool(it.get("claimed")),
                      "kept": it.get("kept") is True,
                      "at_base": pr_impact.key_at_base(impact_doc, it.get("key") or ""),
                      "registry": reg_change.get(it.get("key")),
                      "platform_sensitive": it.get("platform_sensitive", im.get("platform_sensitive")),
                      "quant_sensitive": it.get("quant_sensitive", im.get("quant_sensitive")),
                      "model": it.get("model"), "gguf": it.get("gguf"), "profile": it.get("profile"),
                      "unrun_reason": it.get("unrun_reason", ""),
                      "added_source": it["source"] if str(it.get("source") or "").startswith(("rv:", "redteam:"))
                      else "",
                      "evidence_files": sorted(set(_ev_files(im.get("evidence"))) | set(_ev_files(it.get("evidence"))))})
        seen[it.get("key")] = reach[-1]
    rtr_cat = {c["id"]: c.get("category") for c in challenges if c.get("confirmed")}
    for it in reach:
        k = it["key"]
        it["cls"] = ("direct" if (k in claimed or it["claimed"] or not it["at_base"] or k in reg_change
                                  or it["added_source"]) else "shared")
        m = re.fullmatch(r"redteam:(RTR-\d+)", it["added_source"] or "")
        it["rtr_added"] = bool(m and rtr_cat.get(m.group(1)) in ("missed-reach", "missed-path"))
    return reach


_RV_FIXED = re.compile(r"^\s*(?:[-*]\s*)?RV-FIXED:\s*(RV-\d+)\s+commit=([0-9a-fA-F]{7,40})\s+evidence=(\S+?)\s*$")
_RV_FIXED_LOOSE = re.compile(r"^\s*(?:[-*]\s*)?RV-FIXED:\s*(RV-\d+)")


def load_fix(task_dir: Path, lines: list[str], wt, root=None) -> tuple[dict | None, list[str]]:
    """The `fix` input of score() from pr-fix.json only (RTR-16) and the head section's RV-FIXED lines (RTR-2),
    plus the grader pin check (RTR-4). Returns (None, []) without a pr-fix.json. Read-only git via _run."""
    pf = _read_json(task_dir / "pr-fix.json")
    if not isinstance(pf, dict):
        return None, []
    rounds = [r for r in pf.get("rounds") or [] if isinstance(r, dict)]
    notes: list[str] = []
    rv_fixed: dict[str, dict] = {}
    for ln in lines:
        m = _RV_FIXED.match(ln)
        if not m:
            loose = _RV_FIXED_LOOSE.match(ln)
            if loose:
                rv_fixed[loose.group(1)] = {"commit": "", "evidence": "", "ok": False, "why": "malformed"}
            continue
        rv, commit, evidence = m.group(1), m.group(2).lower(), m.group(3)
        ent = {"commit": commit, "evidence": evidence, "ok": False, "why": "commit-not-in-round"}
        full = None
        for r in rounds:
            if any(str(i.get("id")) == rv for i in r.get("items") or []):
                full = next((str(c) for c in r.get("commits") or [] if str(c).lower().startswith(commit)), None)
                if full:
                    break
        if full:
            f = re.sub(r":\d+(?:-\d+)?$", "", evidence).replace("\\", "/")
            try:
                rc, out = _run(["git", "-C", str(wt), "diff", "--name-only", full + "^", full])
            except Exception:  # noqa: BLE001  (git unavailable: the evidence cannot be shown)
                rc, out = 1, ""
            files = {x.strip().replace("\\", "/") for x in out.splitlines()} if rc == 0 else set()
            if f in files:
                ent["ok"], ent["why"] = True, ""
            else:
                ent["why"] = "evidence-not-in-commit"
        rv_fixed[rv] = ent
    for rv, e in sorted(rv_fixed.items()):
        if not e["ok"]:
            notes.append("rv-fixed-unverified %s %s" % (rv, e["why"]))
    grader_ok, changed = True, []
    pin = pf.get("grader_pin")
    if isinstance(pin, dict) and pin:
        import pr_review
        cur = pr_review.grader_digest(root or TRUSTED_ROOT)
        changed = sorted(k for k in set(pin) | set(cur) if pin.get(k) != cur.get(k))
        grader_ok = not changed
    return ({"original_head_sha": pf.get("original_head_sha"),
             "rounds": [{"n": r.get("n"), "items": list(r.get("items") or []), "commits": list(r.get("commits") or [])}
                        for r in rounds],
             "max_rounds": int((load_policy()[0].get("fix_round") or {}).get("max_rounds") or 2),
             "publish": pf.get("publish") if isinstance(pf.get("publish"), dict) else None,
             "rv_fixed": rv_fixed, "grader_ok": grader_ok, "grader_changed": changed,
             "root": str(root or TRUSTED_ROOT)}, notes)


def build_inputs(task_dir: Path, c1: dict, final: bool) -> dict:
    import pr_impact
    import repo_ult
    import validation_status as vs
    head, base = c1["head_sha"], c1["merge_base"]
    wt = c1.get("worktree")

    def tree_of(sha: str) -> str:
        rc, out = _run(["git", "-C", wt, "rev-parse", sha + "^{tree}"])
        if rc != 0:
            raise ValueError(sha)
        return out.strip()

    def log_of(rec: dict) -> str | None:
        if not isinstance(rec.get("artifact"), str):
            return None
        try:
            return (task_dir / "runs" / re.split(r"[\\/]", rec["artifact"])[-1]).read_text(
                encoding="utf-8", errors="replace")
        except OSError:
            return None

    ts = vs._load_testset(task_dir) or {}
    tcases = {c["id"]: c for c in ts.get("cases") or []}
    by_case = vs._latest_runs_per_case(vs._read_runs(task_dir))
    cases = []
    for cid, c in tcases.items():
        head_runs, base_runs = [], []
        for r in by_case.get(cid, []):
            probs = record_problems(r, c, head, base, task_dir, tree_of, log_of)
            rec = {"outcome": r.get("outcome"), "def_hash": r.get("def_hash"), "artifact": r.get("artifact"),
                   "log": log_of(r) or "", "integrity": not probs, "problems": probs}
            if r.get("at_base"):
                if str(r.get("commit") or "") == base:
                    base_runs.append(rec)
            else:
                rec["fresh"] = str(r.get("commit") or "") == head
                head_runs.append(rec)
        prov = c.get("provenance") or {}
        cases.append({"id": cid, "role": c.get("role", "claim"), "tier": _tier_of(c),
                      "perf": "perf" in str(prov.get("pool", "")), "parts": c.get("parts") or [],
                      "proof": c.get("proof"),
                      "keys": c.get("reach") or [], "head_runs": head_runs, "base_runs": base_runs})
    pscope = _read_json(task_dir / "scope" / "pr-scope.json") or {}
    claims = []
    for cl in pscope.get("claims") or []:
        keys = [f"{m}:{p}" for m in cl.get("models") or [] for p in cl.get("paths") or []]
        keys += [f"feature:{f}" for f in cl.get("features") or []]
        claims.append({"id": cl.get("id"), "kind": cl.get("kind", "change"), "keys": keys})
    reach_doc = _read_json(task_dir / "scope" / "reach.json") or {}
    impact_doc = _read_json(task_dir / "impact.json") or {}
    cf =task_dir / "check-findings.md"
    lines = review_section(cf.read_text(encoding="utf-8", errors="replace") if cf.is_file() else "", head)
    findings, adds, confirmed = parse_findings(lines)
    rt = task_dir / "report-redteam.md"
    challenges = parse_challenges(rt.read_text(encoding="utf-8", errors="replace") if rt.is_file() else "",
                                  confirmed, list(tcases))
    reach = reach_items(task_dir, reach_doc, impact_doc, challenges, pr_impact._claimed_keys(task_dir))
    try:
        import pr_preflight
        mark_model_unavailable(reach, set(pr_preflight.unavailable_quants(task_dir)))
    except Exception:  # noqa: BLE001  (no model record / unreadable: the key stays `unrun`)
        pass
    ult = {"relevant": ult_relevance(c1)}
    for side, sha in (("head", head), ("base", base)):
        r = repo_ult.latest_at(task_dir, sha)
        oc = (r or {}).get("outcome", "missing")
        ult[side] = {"green": "green", "exempt": "green", "fail": "fail"}.get(oc, oc)
        ult[side + "_failed"] = sorted(
            (str(s), str(f.get("binary")), str(f.get("name")))
            for s, st in ((r or {}).get("stages") or {}).items() if isinstance(st, dict)
            for f in st.get("failed_tests") or [] if isinstance(f, dict))
        sts = (r or {}).get("stages") or {}
        ult[side + "_stages"] = {}
        for s in repo_ult.STAGE_NAMES:
            st = sts.get(s) if isinstance(sts.get(s), dict) else None
            ult[side + "_stages"][s] = (
                {"result": "not-run", "reason": "absent", "failed": []} if st is None else
                {"result": st.get("result"), "reason": str(st.get("reason") or ""),
                 "failed": sorted((str(f.get("binary")), str(f.get("name")))
                                  for f in st.get("failed_tests") or [] if isinstance(f, dict)),
                 "counts": _stage_counts(st)})
        ult[side + "_trusted"] = (r is None
                                  or (r.get("kind") != "exempt" and r.get("outcome") == repo_ult._outcome(r.get("stages") or {}, "")))
        ok_rec = True
        if r is not None:  # an exempt record carries `tree` too (repo_ult.py:507): checked like a full one
            try:
                ok_rec = str(r.get("head") or "").startswith(sha[:12]) and r.get("tree") == tree_of(sha)
            except Exception:
                ok_rec = False
        ult[side + "_rec_ok"] = ok_rec
    notes = base_key_problems(task_dir)
    fix, fix_notes = load_fix(task_dir, lines, wt)
    return {"fix": fix, "head_sha": head, "merge_base": base, "harness_touched": bool(c1.get("harness_touched")),
            "harness_gaps": open_gap_ids(task_dir),
            "stage_failures": stage_failures(task_dir, final), "findings": findings, "reach_adds": adds,
            "challenges": challenges, "required_paths": list(pscope.get("required_paths") or []),
            "claims": claims, "claims_declared": len(claims), "cases": cases, "reach": reach, "ult": ult,
            "integrity_notes": notes + fix_notes, "not_scored": ["stage-check:R1b"] if notes else [],
            "judgements": {},
            "attempt": 1}


_INPUT_FILES = ("pr-intake.json", "scope/pr-scope.json", "scope/reach.json", "validation-testset.yaml",
                "validation-status.json", "validation-runs.jsonl", "repo-ult-runs.jsonl", "check-findings.md",
                "report-redteam.md", "impact.json", "harness-gaps.md")


def input_hashes(task_dir: Path) -> dict:
    out = {}
    for n in _INPUT_FILES:
        p = task_dir / n
        if p.is_file():
            out[n] = hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((task_dir / "diagnosis").glob("*.md")) if (task_dir / "diagnosis").is_dir() else []:
        out["diagnosis/" + p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# ---------------------------------------------------------------- report (section 9)


def _first_round_lines(task_dir: Path, res: dict) -> list[tuple[str, str]]:
    """(RV id, "SEV loc text") of the findings of the original head section (display only)."""
    cf = task_dir / "check-findings.md"
    orig = str(res.get("original_head_sha") or "")
    if not orig or not cf.is_file():
        return []
    fs, _a, _c = parse_findings(review_section(cf.read_text(encoding="utf-8", errors="replace"), orig))
    return [(f["rv"], f"{f['sev']} {f['loc']} {f.get('text', '')}".strip()) for f in fs]


def render_report(c1: dict, res: dict, task_dir: Path, policy_sha: str, draft: bool) -> str:
    L: list[str] = []
    L.append("# PR review report" + (" (DRAFT)" if draft else ""))
    L.append("")
    L.append(f"- PR: #{c1.get('number')} {c1.get('url')} - {c1.get('title')} (author {c1.get('author')})")
    L.append(f"- head sha: {res['head_sha']}  merge-base: {res['merge_base']}")
    L.append(f"- review task: {task_dir.name}  policy sha256: {policy_sha}")
    L.append("- generated by review_score.py (never hand-edited)")
    L.append("")
    pf_note = ""
    if res["status"] == "PASS" and int(res.get("round") or 1) > 1:
        pf_note = f" post-fix PASS after {int(res['round']) - 1} round(s)"
    L.append(f"## Verdict: {res['status']} ({res['verdict'] or 'none'}) basis={res.get('fail_basis') or 'none'}  "
             f"hard fails: {', '.join(res['hard_fails']) or 'none'}{pf_note}")
    L.append("")
    m = res["marks"]
    L.append("| score | value | pass mark |")
    L.append("|---|---|---|")
    L.append(f"| C coding | {res['C']:.2f} | {m['C']} |")
    L.append(f"| T tests | {res['T']:.2f} | {m['T']} |")
    L.append(f"| R regression | {res['R']:.2f} | {m['R']} |")
    L.append(f"| D red-team deduction | {res['D']:.2f} | - |")
    L.append(f"| F final | {res['F']:.2f} | {m['F']} |")
    L.append("")
    if res.get("not_scored"):
        L.append("## NOT-SCORED (remedy, then re-run once)")
        for r_ in res.get("remedy") or []:
            L.append(f"- {r_['reason']}: {r_['remedy']}")
        L.append("")
    rnd = int(res.get("round") or 1)
    if res.get("fixed") or rnd > 1:
        L.append(f"## Found and fixed (round {rnd - 1})")
        first = {}
        for ln in _first_round_lines(task_dir, res):
            first.setdefault(ln[0], ln[1])
        for fx in res.get("fixed") or []:
            L.append(f"- {fx['item']}: {first.get(fx['item'], '-')} | round {fx.get('round')} "
                     f"commits={','.join(str(c)[:12] for c in fx.get('commits') or []) or '-'} "
                     f"evidence={fx.get('evidence') or '-'}")
        if not res.get("fixed"):
            L.append("none")
        L.append("")
    if res.get("open_after_fix") or res.get("rv_pending"):
        L.append("## Open after fix")
        for o in res.get("open_after_fix") or []:
            L.append(f"- {o}")
        for p_ in res.get("rv_pending") or []:
            L.append(f"- {p_['rv']} (RV-FIXED pending: {p_['why']})")
        L.append("")
    L.append("## Defects (why FAIL)")
    for d in res.get("defects") or []:
        L.append(f"- {d}")
    if not res.get("defects"):
        L.append("none")
    L.append("")
    L.append("## Unproven (fail-safe)")
    for u in res.get("unproven") or []:
        L.append(f"- {u['item']}: {u['reason']} class={u['class']} judgement={u.get('judgement') or 'none'}")
    for n in res.get("integrity_notes") or []:
        L.append(f"- record-integrity: {n}")
    if not res.get("unproven") and not res.get("integrity_notes"):
        L.append("none")
    L.append("")
    L.append("## Judged items")
    for j in res.get("judged") or []:
        L.append(f"- {j['item']}: {j['chosen']} decision={j['d_id']} pipeline={j['pr_id']} scout={j['scout']} "
                 f"reviewers={','.join(str(x) for x in j['reviewers']) or '-'} overridden={j['overridden'] or 'no'}")
    if not res.get("judged"):
        L.append("none")
    L.append("")
    L.append("## Noise (informational)")
    for n in res.get("noise") or []:
        L.append(f"- {n['item']}: {n['rule']}")
    if not res.get("noise"):
        L.append("none")
    L.append("")
    L.append("## Harness gaps (informational)")
    L.append(", ".join(res.get("harness_gaps") or []) or "none")
    for g in res.get("harness_gaps") or []:
        L.append(f"- harness-gap: {g}")
    L.append("")
    L.append("## Paths and claim cases")
    for c in res["claim_cases"]:
        L.append(f"- {c['id']} ({c['tier']}): {c['state']}{' (pre-existing)' if c['pre_existing'] else ''}")
    L.append("")
    L.append("## Reach (regression / blast radius)")
    for r in res["reach"]:
        extra = f" [{', '.join(r['flags'])}]" if r["flags"] else ""
        why = f" reason={r['unrun_reason']}" if r["unrun_reason"] else ""
        reg = f" registry={r['registry']}" if r.get("registry") else ""
        L.append(f"- {r['key']}: {r['status']} class={r.get('cls', '-')} disposition={r.get('disposition', '-')}"
                 f"{why}{extra} at_base={str(r.get('at_base', True)).lower()}{reg} "
                 f"cases={','.join(r['cases']) or '-'} evidence={';'.join(r['evidence']) or '-'}")
    L.append("")
    u = res.get("ult") or {}
    L.append("## Repo ULT")
    L.append(f"- head={u.get('head')} base={u.get('base')} status={u.get('status')} "
             f"new_failures={'; '.join(u.get('new_failures') or []) or 'none'}")
    if u.get("stages"):
        L.append("- stages: " + ", ".join(f"{s}={v}" for s, v in u["stages"].items()))
    L.append("")
    L.append("## RV findings")
    for f in sorted(res["findings"], key=lambda f: SEV_ORDER.get(f["sev"], 9)):
        esc = f" ({f['escalated']})" if f.get("escalated") else ""
        L.append(f"- {f['sev']} {f['rv']} {f['loc']}{esc} {f.get('text', '')}")
    L.append("")
    diag = task_dir / "diagnosis"
    L.append("## Diagnoses")
    for p in sorted(diag.glob("*.md")) if diag.is_dir() else []:
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("DIAGNOSIS "):
                L.append(f"- {ln}  ({p.name})")
    L.append("")
    L.append("## Residual risks (environment)")
    L.append("- PR code runs as the reviewer's OS user, so it can read the environment and memory of every "
             "ancestor process (shell, agent CLI, harness), credential files (`~/.ssh`, gh `hosts.yml`, "
             "`~/.git-credentials`) and the Windows Credential Manager.")
    L.append("- The R4 scrub clears only the child's own environment; it does not touch ancestor processes or "
             "credential files.")
    L.append("- The R4 guard refuses to start while a GitHub token variable (GH_*/GITHUB_* name containing TOKEN, "
             "PAT, PASSWORD or SECRET; the rule also matches GITHUB_PATH, a path variable) is set in the harness "
             "environment; it does not cover "
             "`perf_vs_base.py` run directly, a case command run by hand outside validation_status, the remote "
             "GPU path (only the local harness environment is checked), non-GitHub secrets in ancestors, or "
             "credential files and stores.")
    L.append("- On the remote GPU path (`LAIATH_GPU_EXEC` other than `local`) the PR code gets no scrub; it runs "
             "with the remote shell's environment.")
    L.append("- PR code can also write as the reviewer: the main checkout's `.git/hooks` and `.git/config` "
             "(shared through the review worktree's git common dir), `~/.cargo/config.toml`, shell profiles, "
             "user site-packages, the harness scripts; after a run, treat the checkout and the home directory "
             "as untrusted until checked.")
    L.append("- The guard matches GH_*/GITHUB_* names only: a GitHub token held under another name (GHCR_TOKEN, "
             "CR_PAT, HOMEBREW_GITHUB_API_TOKEN, GIT_TOKEN) is not refused, though it is still removed from the "
             "child's environment.")
    L.append("- Closure is a container or a separate OS user.")
    L.append("")
    L.append("## Posting")
    pub = res.get("publish") or {}
    if pub:
        L.append(f"- publish state: {pub.get('state')} ref={pub.get('ref') or '-'} "
                 f"new PR={pub.get('new_pr_url') or '-'}")
        rg = pub.get("range") or {}
        if rg:
            L.append(f"- publish range: from={rg.get('from')} to={rg.get('to')} "
                     f"commits={','.join(str(c)[:12] for c in rg.get('commits') or []) or '-'}")
    else:
        L.append("No fix round ran; nothing was pushed or opened. The CI job or a person copies the verdict "
                 "line below, and the verdict, score table, path and reach sections above, into a review.")
    L.append("")
    cam = _read_json(task_dir / "pr-fix.json") or {}
    cam = cam.get("close_after_merge") if isinstance(cam.get("close_after_merge"), dict) else {}
    if cam.get("state") == "waiting":
        L.append("## Follow-ups")
        L.append(f"- `pr_fix.py close-original {task_dir.name}` (owner: the maintainer who merges PR "
                 f"#{cam.get('new_pr')}; closes original PR #{cam.get('original')} after the merge)")
        L.append("")
    L.append(verdict_line(res))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- CLI


def _task_dir(arg: str) -> Path:
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    q = TRUSTED_ROOT / arg
    return q.resolve() if q.is_dir() else p.resolve()


def _med_up_files(findings: list[dict]) -> set[str]:
    return {re.sub(r":\d+$", "", str(f.get("loc") or "")) for f in findings
            if f.get("sev") in ("MED", "HIGH", "BLOCK") and f.get("loc")}


def attach_judgements(inputs: dict, policy: dict, root=None) -> dict:
    """Fill inputs["judgements"] for every UNPROVEN reach key that has a recorded judgement (pr_judge verify + guards).
    A key whose decision is not in the ledger gets no entry: it is a remediable `judge-missing` reason."""
    import pr_judge
    pre = score(dict(inputs, judgements={}, attempt=2), policy)
    mv = _med_up_files(inputs.get("findings") or [])
    out: dict = {}
    for r in pre["reach"]:
        if r["disposition"] != "unproven":
            continue
        d_id, pr_id = pr_judge.ids(inputs["head_sha"], r["key"])
        try:
            v = pr_judge.verify(root, d_id, pr_id, r["cls"])
        except Exception:  # noqa: BLE001  (library or root unreadable: treated as not recorded)
            continue
        if v.get("why") == "ledger-missing":
            continue
        g = pr_judge.apply_guards(v, r["cls"], set(r["evidence_files"]), mv, r["rtr_added"])
        out[r["key"]] = dict(g, d_id=d_id, pr_id=pr_id, scout=v.get("scout"), reviewers=v.get("reviewers") or [])
    inputs["judgements"] = out
    return inputs


def judge_lines(c1: dict, inputs: dict, policy: dict) -> list[str]:
    """One pr_judge.question_line per UNPROVEN reach key without a valid judgement (plan.md 2.2)."""
    import pr_judge
    res = score(dict(inputs, attempt=2), policy)
    mv = _med_up_files(inputs.get("findings") or [])
    ran = {r["key"]: r["status"] for r in res["reach"] if r["disposition"] in ("ok", "pre-existing")}
    out = []
    for r in res["reach"]:
        if r["disposition"] != "unproven" or r["key"] in (inputs.get("judgements") or {}):
            continue
        ev = set(r["evidence_files"])
        item = {"key": r["key"], "cls": r["cls"], "status": r["status"], "unrun_reason": r["unrun_reason"],
                "evidence": sorted(ev),
                "finding_locs": [f["loc"] for f in inputs.get("findings") or [] if f.get("loc")
                                 and re.sub(r":\d+$", "", f["loc"]) in ev],
                "same_file_items": ["%s=%s" % (o["key"], ran[o["key"]]) for o in res["reach"]
                                    if o["key"] in ran and o["key"] != r["key"] and ev & set(o["evidence_files"])]}
        out.append(pr_judge.question_line({"number": c1.get("number")}, inputs["head_sha"], item))
    return out


def _problem_result(c1: dict, policy: dict, psha: str, problem: str, attempt: int, task_dir: Path) -> dict:
    """Result when no inputs can be read (worktree problem): NOT-SCORED once, then a fail-safe FAIL (plan.md 2.4)."""
    res = {"schema": SCHEMA, "head_sha": c1["head_sha"], "merge_base": c1.get("merge_base"),
           "policy_sha256": psha, "C": 0.0, "T": 0.0, "R": 0.0, "D": 0.0, "F": 0.0, "T_defined": False,
           "marks": dict(policy["marks"]), "hard_fails": [], "defects": [], "noise": [], "judged": [],
           "flags": [], "reach": [], "findings": [], "integrity_notes": [], "harness_gaps": [],
           "claim_cases": [], "ult": {}, "attempt": attempt, "inputs": input_hashes(task_dir)}
    if attempt <= 1:
        res.update(status="NOT-SCORED", verdict=None, fail_basis=None, not_scored=[problem], unproven=[],
                   remedy=[{"reason": problem, "remedy": remedy_of(problem)}])
    else:
        res.update(status="FAIL", verdict="REQUEST-CHANGES", fail_basis="unproven", not_scored=[], remedy=[],
                   unproven=[{"item": problem, "reason": problem, "class": "remediable", "judgement": None}])
    return res


def _prev_not_scored(prev: dict | None, head: str) -> bool:
    """True when `prev` is a non-draft NOT-SCORED file at this head (a draft never counts as an attempt)."""
    return (isinstance(prev, dict) and prev.get("status") == "NOT-SCORED" and prev.get("head_sha") == head
            and not prev.get("draft"))


def _attempt_for(prev: dict | None, head: str, reasons: list[str]) -> int:
    """2 when the previous non-draft file is a NOT-SCORED at this head with the same reasons (one retry, then a
    verdict), or when this head already had two non-draft NOT-SCORED results (hard ceiling, any reason set)."""
    if not _prev_not_scored(prev, head):
        return 1
    if sorted(prev.get("not_scored") or []) == sorted(reasons) or int(prev.get("not_scored_runs") or 0) >= 2:
        return 2
    return 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    draft, check, judge = "--draft" in args, "--check" in args, "--judge-list" in args
    pos = [a for a in args if not a.startswith("--")]
    if len(pos) != 1:
        print("usage: review_score.py <task> [--draft | --check | --judge-list]", file=sys.stderr)
        return 2
    task_dir = _task_dir(pos[0])
    c1 = _read_json(task_dir / "pr-intake.json")
    if not c1 or not c1.get("head_sha"):
        print("review_score: pr-intake.json missing or malformed", file=sys.stderr)
        return 2
    prev = _read_json(task_dir / "review-score.json")
    # A draft (R5) never writes review-score.json: it is no attempt and no result.
    out_json = task_dir / ("review-score.draft.json" if draft else "review-score.json")
    if check:
        cur = prev or {}
        ok = cur.get("status") in ("PASS", "FAIL") and cur.get("head_sha") == c1["head_sha"]
        print("review-score check %s" % ("ok" if ok else "FAILED (no PASS or FAIL review-score.json at the current head)"))
        return 0 if ok else 1
    policy, psha = load_policy()
    if judge:
        inputs = attach_judgements(build_inputs(task_dir, c1, final=False), policy)
        for ln in judge_lines(c1, inputs, policy):
            print(ln)
        return 0
    problem = worktree_problem(c1)
    if problem:
        res = _problem_result(c1, policy, psha, problem,
                              1 if draft else _attempt_for(prev, c1["head_sha"], [problem]), task_dir)
    else:
        inputs = attach_judgements(build_inputs(task_dir, c1, final=not draft), policy)
        res = score(inputs, policy)
        if (not draft and res["status"] == "NOT-SCORED"
                and _attempt_for(prev, c1["head_sha"], res["not_scored"]) == 2):
            res = score(dict(inputs, attempt=2), policy)
        res["policy_sha256"] = psha
        res["inputs"] = input_hashes(task_dir)
    res["draft"] = draft
    prior = int(prev.get("not_scored_runs") or 0) if _prev_not_scored(prev, c1["head_sha"]) else 0
    res["not_scored_runs"] = 0 if draft else (prior + 1 if res["status"] == "NOT-SCORED" else 0)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    name = "review-report.draft.md" if draft else "review-report.md"
    if not (problem and res["status"] == "NOT-SCORED"):
        (task_dir / name).write_text(render_report(c1, res, task_dir, psha, draft), encoding="utf-8")
    print(golden_line("task", res))
    print("review_score: %s verdict=%s wrote %s" % (res["status"], res["verdict"] or "none", name))
    print(verdict_line(res))
    if draft:
        return 0
    return 0 if res["status"] in ("PASS", "FAIL") else 3


if __name__ == "__main__":
    sys.exit(main())
