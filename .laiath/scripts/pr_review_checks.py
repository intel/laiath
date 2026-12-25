#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PR review pipeline R2..R5 checks: testset-check, runs-check, rv-check, redteam-check (plan.md C4, C6, C7, D6).

Usage (through pr_review.py, which dispatches here):
  pr_review.py testset-check <task>   C4 rules over validation-testset.yaml + scope + reach
  pr_review.py runs-check <task>      records at head / at base, repo-ult, diagnoses
  pr_review.py rv-check <task>        every rv-candidates.txt id answered; check verdict record
  pr_review.py redteam-check <task>   every RTR-<n> has one disposition
Report only: any subprocess goes through `pr_review.run_allowed` (this module starts none).
Exit 0 ok / 1 findings.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import check_verdict  # noqa: E402
import pr_impact  # noqa: E402
import pr_review  # noqa: E402
import regress_parity  # noqa: E402  (trusted sibling: REGISTRY / ALIASES)
import repo_ult  # noqa: E402
import validation_status  # noqa: E402

POLICY_PATH = pr_review.TRUSTED_ROOT / ".laiath" / "pr-review-policy.json"
REACH_FILE = Path("scope") / "reach.json"
FINDINGS_FILE = "check-findings.md"
CANDIDATES_FILE = "rv-candidates.txt"
REDTEAM_FILE = "report-redteam.md"
DIAG_CLASSES = ("pr-bug", "pre-existing", "env", "testset-wrong")
_OUTPUT_READ_RE = re.compile(
    r"output text|output-text|marker|leak|repetition|n-gram|ngram|digest|parity|text check|generated text",
    re.IGNORECASE)
_SCRIPT_EXT = (".py", ".sh", ".ps1", ".bat", ".cmd")

Findings = list[tuple[str, str]]


# --------------------------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------------------------

def _policy() -> dict:
    return pr_review._read_json(POLICY_PATH) or {}


def _cases(task_dir: Path) -> list[dict]:
    ts = validation_status._load_testset(Path(task_dir)) or {}
    return [c for c in ts.get("cases") or [] if isinstance(c, dict) and c.get("id")]


def _part(key: str) -> str:
    return "" if key.startswith("feature:") else key.rsplit(":", 1)[-1]


def _kept_keys(reach: dict) -> list[str]:
    skip = pr_impact.unsupported_quant_keys()  # an unsupported quant is never required (policy `unsupported`)
    return [i["key"] for i in reach.get("items") or []
            if isinstance(i, dict) and i.get("key") and i.get("kept") is True and i["key"] not in skip]


def _unrun_model_unavailable(reach: dict, key: str, task_dir: Path) -> bool:
    """True when a kept item of `key` is recorded unrun: model-unavailable with an existing in-task evidence file."""
    root = Path(task_dir).resolve()
    for i in reach.get("items") or []:
        if not (isinstance(i, dict) and i.get("key") == key and i.get("kept") is True):
            continue
        ev = i.get("unrun_evidence")
        if i.get("unrun_reason") != "model-unavailable" or not isinstance(ev, str) or not ev.strip():
            continue
        p = (root / ev).resolve()
        if p.is_file() and root in p.parents:
            return True
    return False


def _claim_kinds(scope: dict, key: str) -> list[str]:
    """Kinds of the C2 claims that name `key` (a `*:part` claim names every `<model>:part`)."""
    kinds = []
    for cl in scope.get("claims") or []:
        if not isinstance(cl, dict):
            continue
        for k, _p in pr_review._claim_keys(cl):
            if k == key or (k.startswith("*:") and key.endswith(k[1:])):
                kinds.append(cl.get("kind"))
    return kinds


def _section(text: str, head_sha: str) -> str:
    """Body of the `## pr-review <head_sha>` heading of check-findings.md (RT-11); '' when absent."""
    out: list[str] = []
    inside = False
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*?)\s*$", line)
        if m:
            parts = m.group(1).split()
            inside = (len(parts) == 2 and parts[0] == "pr-review" and len(parts[1]) >= 12
                      and (head_sha.startswith(parts[1]) or parts[1].startswith(head_sha)))
            continue
        if inside:
            out.append(line)
    return "\n".join(out)


def _head_sha(task_dir: Path) -> tuple[str, Findings]:
    c1 = pr_review.load_intake(task_dir)
    if c1 is None or not c1.get("head_sha"):
        return "", [("intake-missing", f"{pr_review.INTAKE_FILE} missing or without head_sha")]
    return str(c1["head_sha"]), []


def _norm_path(s: str) -> str:
    s = s.strip().strip("\"'").replace("\\", "/")
    m = re.match(r"^/([A-Za-z])/(.*)$", s)  # git-bash /c/x -> c:/x
    if m:
        s = f"{m.group(1)}:/{m.group(2)}"
    return s.lower()


def _is_abs(s: str) -> bool:
    return s.startswith("/") or bool(re.match(r"^[a-z]:/", s))


def _under(path: str, root: str) -> bool:
    p, r = _norm_path(path), _norm_path(root).rstrip("/")
    return _is_abs(p) and ".." not in p.split("/") and p.startswith(r + "/")


_REACH_MARKERS = ("REACH_OK", "REACH_STATIC", "REACH_EXERCISED")


def _key_names(key: str) -> set[str]:
    """The key, its canonical registry id and every legacy alias of it (`REACH_OK feature:radix` stays valid)."""
    canon = regress_parity.ALIASES.get(key, key)
    return {key, canon} | {a for a, t in regress_parity.ALIASES.items() if t == canon}


def _missing_force(ent: dict, case: dict, cmd: str) -> list[str]:
    """force.argv / force.env entries of a registry entry that the case does not carry."""
    srv = case.get("server") if isinstance(case.get("server"), dict) else {}
    argv = [t if isinstance(t, str) else str(t) for t in srv.get("argv") or []]
    force = ent.get("force") or {}
    miss: list[str] = []
    for f in force.get("argv") or []:
        if regress_parity._unforced({"force": {"argv": [f]}}, argv):
            miss.append(f)
    env = srv.get("env")
    env_names = set(env) if isinstance(env, (dict, list)) else set()
    for name in force.get("env") or []:
        if name not in env_names and not re.search(r"(?:^|\s)" + re.escape(name) + r"=", cmd):
            miss.append(name)
    return miss


def _config_path_findings(case: dict, cmd: str, task_dir: Path) -> Findings:
    """`LAIATH_DECISION_CONFIG=<p>` / `--decision-config <p>` must name a config recorded in model-source.json."""
    toks = [t for t in re.findall(r"\"[^\"]*\"|'[^']*'|\S+", cmd)]
    paths: list[str] = []
    for i, t in enumerate(toks):
        name, eq, val = t.partition("=")
        if name == "LAIATH_DECISION_CONFIG" and eq:
            paths.append(val)
        elif name == "--decision-config":
            if eq:
                paths.append(val)
            elif i + 1 < len(toks):
                paths.append(toks[i + 1])
    if not paths:
        return []
    rec = pr_review._read_json(task_dir / "model-source.json")
    if rec is None:
        return [("config-path-unrecorded", f"{case['id']}: {p.strip(chr(34) + chr(39))}: no model-source.json")
                for p in paths]
    allowed: set[str] = set()
    root = _norm_path(str(pr_review.TRUSTED_ROOT)).rstrip("/")
    tdir = _norm_path(str(task_dir)).rstrip("/")
    entries = [cf for m in rec.get("models") or [] if isinstance(m, dict) for cf in (m.get("configs") or [])]
    entries += list(rec.get("extra_configs") or [])
    for cf in entries:
        rp = _norm_path(str((cf or {}).get("path") or "")).lstrip("/")
        if not rp:
            continue
        allowed.add(rp)
        allowed.add(f"{tdir}/{rp}")
        if tdir.startswith(root + "/"):
            allowed.add(f"{tdir[len(root) + 1:]}/{rp}")
            allowed.add(f"{root}/{tdir[len(root) + 1:]}/{rp}")
    out: Findings = []
    for p in paths:
        n = _norm_path(p)
        if n not in allowed and not (n.startswith(root + "/") and n[len(root) + 1:] in allowed):
            out.append(("config-path-unrecorded",
                        f"{case['id']}: {p.strip(chr(34) + chr(39))} is neither a models[].configs[].path nor an extra_configs[].path of model-source.json"))
    return out


def _policy_tokens(toks: list[str]) -> list[str]:
    """Values of `--policy <p>` / `--policy=<p>` tokens of a tokenised command, and of every argparse
    `allow_abbrev` form of it (`--p`, `--pol=`...: a prefix that is unique among regress_parity.py's long options)."""
    try:
        src = (Path(__file__).resolve().parent / "regress_parity.py").read_text(encoding="utf-8")
        longs = {"--help"}
        # every `--name` literal among the leading string args of each add_argument( call (short flag may come first)
        for call in re.findall(r"add_argument\(\s*((?:[\"'][^\"']*[\"']\s*,\s*)*[\"'][^\"']*[\"'])", src):
            longs |= set(re.findall(r"--[A-Za-z][\w-]*", call))
    except OSError:
        longs = {"--policy", "--help"}
    names = {"--policy"} | {"--" + "policy"[:n] for n in range(1, len("policy"))
                            if sum(1 for o in longs if o.startswith("--" + "policy"[:n])) == 1}
    pol = []
    for i, t in enumerate(toks):
        name, eq, val = t.partition("=")
        if name in names:
            if eq:
                pol.append(val.strip("\"'"))
            elif i + 1 < len(toks):
                pol.append(toks[i + 1])
    return pol


# --------------------------------------------------------------------------------------------
# testset-check (C4)
# --------------------------------------------------------------------------------------------

def testset_findings(task_dir) -> Findings:
    task_dir = Path(task_dir)
    out: Findings = []
    scope = pr_review._read_json(task_dir / pr_review.SCOPE_FILE)
    reach = pr_review._read_json(task_dir / REACH_FILE)
    if scope is None:
        return [("scope-missing", f"{pr_review.SCOPE_FILE} missing or not a JSON object")]
    if reach is None:
        return [("reach-missing", f"{REACH_FILE} missing or not a JSON object")]
    trusted = str(pr_review.TRUSTED_ROOT)
    cases = _cases(task_dir)

    budget = (_policy().get("budget") or {}).get("max_cases")
    if isinstance(budget, int) and len(cases) > budget:
        out.append(("over-budget", f"{len(cases)} cases > policy budget.max_cases {budget}"))

    def reach_of(c: dict) -> list[str]:
        return [k for k in c.get("reach") or [] if isinstance(k, str)]

    claim_cases = [c for c in cases if c.get("role") == "claim"]
    regr_cases = [c for c in cases if c.get("role") == "regression"]

    # claimed-untested: every required part has a claim case
    for part in scope.get("required_paths") or []:
        hit = any(part == c.get("part") or part in (c.get("parts") or [])
                  or any(_part(k) == part for k in reach_of(c)) for c in claim_cases)
        if not hit:
            out.append(("claimed-untested", f"required part {part} has no role: claim case"))

    # reach-uncovered: every kept key existing at base has a regression case runnable at base
    impact = pr_review._read_json(task_dir / "impact.json") or {}
    for key in _kept_keys(reach):
        if _unrun_model_unavailable(reach, key, task_dir):
            continue
        if not pr_impact.key_at_base(impact, key):
            if not any(key in reach_of(c) for c in claim_cases):
                out.append(("new-key-untested", f"kept key {key} does not exist at base and has no role: claim case"))
            continue
        cov = [c for c in regr_cases if key in reach_of(c)]
        if not cov:
            out.append(("reach-uncovered", f"kept key {key} has no role: regression case"))
        elif not any(not c.get("new") for c in cov):
            out.append(("reach-uncovered", f"kept key {key}: every regression case is new: true, none can run at base"))

    # proof: fix cases
    def _drivers_ok(c: dict) -> bool:
        cmd = str((c.get("run") or {}).get("cmd") or "")
        toks = [t.strip("\"'") for t in re.findall(r"\"[^\"]*\"|'[^']*'|\S+", cmd)]
        scripts = [t for t in toks if _norm_path(t).endswith(_SCRIPT_EXT)]
        return bool(scripts) and all(_under(t, trusted) for t in scripts)

    for c in cases:
        if c.get("proof") is None:
            continue
        bad = []
        if c.get("proof") != "fix":
            bad.append(f"proof {c.get('proof')!r} is not 'fix'")
        if c.get("role") != "claim":
            bad.append("role is not claim")
        if c.get("new"):
            bad.append("new is true (cannot run at base)")
        if not _drivers_ok(c):
            bad.append("cmd does not name its driver by an absolute path under trusted_root")
        for k in reach_of(c):
            if not any(x in ("fix", "change") for x in _claim_kinds(scope, k)):
                bad.append(f"reach key {k} has no fix/change claim")
            if not pr_impact.key_at_base(impact, k):
                bad.append(f"reach key {k} does not exist at base")
        pcmd = str((c.get("run") or {}).get("cmd") or "")
        ptoks = [t.strip("\"'") for t in re.findall(r"\"[^\"]*\"|'[^']*'|\S+", pcmd)]
        if any(not _under(p, trusted) for p in _policy_tokens(ptoks)):
            bad.append("--policy ... is not an absolute path under trusted_root")
        for b in bad:
            out.append(("fix-proof-invalid", f"{c['id']}: {b}"))

    # per regression case: REACH_OK evidence, trusted driver
    for c in regr_cases:
        cid = c["id"]
        pats = [e for e in c.get("evidence_required") or [] if isinstance(e, dict)]
        cmd = str((c.get("run") or {}).get("cmd") or "")
        for key in reach_of(c):
            names = _key_names(key)
            ok = any(any(m in str(e.get("pattern", "")) for m in _REACH_MARKERS)
                     and any(n in str(e.get("pattern", "")) for n in names)
                     and str(e.get("why", "")).strip() for e in pats)
            if not ok:
                out.append(("reach-evidence-missing",
                            f"{cid}: no evidence_required `REACH_OK|REACH_STATIC|REACH_EXERCISED {key}` entry with a why"))
            ent = regress_parity.resolve_key(key)
            if ent is None:
                continue
            if ent.get("kind") == "offline":
                out.append(("reach-offline-key", f"{cid}: reach key {key} is kind offline (not a server path)"))
                continue
            miss = _missing_force(ent, c, cmd)
            if miss:
                out.append(("reach-force-missing",
                            f"{cid}: reach key {key} needs {', '.join(miss)} in server.argv/server.env/cmd"))
        out.extend(_config_path_findings(c, cmd, task_dir))
        toks = [t.strip("\"'") for t in re.findall(r"\"[^\"]*\"|'[^']*'|\S+", cmd)]
        scripts = [t for t in toks if _norm_path(t).endswith(_SCRIPT_EXT)]
        bad = [t for t in scripts if not _under(t, trusted)]
        if not scripts or bad:
            out.append(("untrusted-driver",
                        f"{cid}: driver {bad or 'not named'} is not an absolute path under trusted_root {trusted}"))
        badpol = [p for p in _policy_tokens(toks) if not _under(p, trusted)]
        if badpol:
            out.append(("untrusted-driver",
                        f"{cid}: --policy {badpol} is not an absolute path under trusted_root {trusted}"))

    # pass-reads-output: GPU e2e pass text names an output-text check
    for c in cases:
        if str(c.get("machine") or "") == "gpu" and not _OUTPUT_READ_RE.search(str(c.get("pass") or "")):
            out.append(("pass-reads-output", f"{c['id']}: GPU e2e pass text names no output-text check"))
    return out


# --------------------------------------------------------------------------------------------
# runs-check (D6)
# --------------------------------------------------------------------------------------------

def _sha_eq(a, b) -> bool:
    a, b = str(a or ""), str(b or "")
    return bool(a and b and (a.startswith(b) or b.startswith(a)))


def runs_findings(task_dir) -> Findings:
    task_dir = Path(task_dir)
    c1 = pr_review.load_intake(task_dir)
    if c1 is None:
        return [("intake-missing", f"{pr_review.INTAKE_FILE} missing")]
    head, base = c1.get("head_sha"), c1.get("merge_base")
    runs = validation_status._read_runs(task_dir)
    out: Findings = []
    for c in _cases(task_dir):
        cid = c["id"]
        mine = [r for r in runs if r.get("case") == cid]
        heads = [r for r in mine if not r.get("at_base") and _sha_eq(r.get("commit"), head)]
        if not heads:
            out.append(("run-missing", f"{cid}: no record at head_sha {str(head)[:12]}"))
        if (c.get("role") == "regression" or c.get("proof") == "fix") and not any(
                r.get("at_base") and _sha_eq(r.get("commit"), base) for r in mine):
            out.append(("base-run-missing", f"{cid}: no --at-base record at merge_base {str(base)[:12]}"))
        if heads and heads[-1].get("outcome") in ("FAIL", "INCONCLUSIVE"):
            f = task_dir / "diagnosis" / f"{cid}.md"
            if not f.is_file():
                out.append(("diagnosis-missing", f"{cid}: latest record {heads[-1].get('outcome')} and no diagnosis/{cid}.md"))
            else:
                pat = re.compile(r"^DIAGNOSIS\s+" + re.escape(cid) + r"\s+class=(" + "|".join(DIAG_CLASSES) + r")\b",
                                 re.MULTILINE)
                if not pat.search(f.read_text(encoding="utf-8", errors="replace")):
                    out.append(("diagnosis-malformed", f"diagnosis/{cid}.md has no `DIAGNOSIS {cid} class=<{'|'.join(DIAG_CLASSES)}>` line"))
    ru_head = repo_ult.latest_at(task_dir, head)
    if ru_head is None:
        out.append(("repo-ult-missing", f"no repo-ult record at head {str(head)[:12]}"))
    elif ru_head.get("outcome") == "fail" and repo_ult.latest_at(task_dir, base) is None:
        out.append(("repo-ult-base-missing", f"repo-ult failed at head and no repo-ult record at merge_base {str(base)[:12]}"))
    return out


# --------------------------------------------------------------------------------------------
# rv-check (C6)
# --------------------------------------------------------------------------------------------

def rv_findings(task_dir) -> Findings:
    task_dir = Path(task_dir)
    head, out = _head_sha(task_dir)
    if out:
        return out
    cand_p = task_dir / CANDIDATES_FILE
    if not cand_p.is_file():
        return [("candidates-missing", f"{CANDIDATES_FILE} missing (run pr_rv_scan.py first)")]
    fp = task_dir / FINDINGS_FILE
    sec = _section(fp.read_text(encoding="utf-8", errors="replace"), head) if fp.is_file() else ""
    if not sec.strip():
        out.append(("section-missing", f"{FINDINGS_FILE} has no `## pr-review {head}` section"))
    lines = sec.splitlines()
    for raw in cand_p.read_text(encoding="utf-8", errors="replace").splitlines():
        t = raw.split()
        if len(t) < 3 or t[0] != "RV-CANDIDATE":
            continue
        cand, rv = t[1], t[2]
        loc = t[3] if len(t) > 3 else ""
        answered = False
        for ln in lines:
            w = ln.split()
            if len(w) >= 2 and w[0] == "RV-DISMISSED" and w[1] == cand:
                answered = True
            elif _FINDING_RE.match(ln) and (cand in w or (rv in w and loc and loc in w)):
                answered = True
            if answered:
                break
        if not answered:
            out.append(("candidate-unanswered", f"{cand} ({rv} {loc}): no FINDING or RV-DISMISSED line under `## pr-review {head[:12]}`"))
    if check_verdict.latest(task_dir, mode="pr-review", sha=head) is None:
        out.append(("verdict-missing", f"no check_verdict record --mode pr-review --sha {head[:12]}"))
    return out


_FINDING_RE = re.compile(r"^\s*-?\s*FINDING\s+(BLOCK|HIGH|MED|LOW)\b")


# --------------------------------------------------------------------------------------------
# redteam-check (C7)
# --------------------------------------------------------------------------------------------

_CHALLENGE_RE = re.compile(r"^\s*-?\s*CHALLENGE\s+(\S+)\s+(BLOCK|HIGH|MED)\s+(RTR-\d+)\b")
_CONFIRMED_RE = re.compile(r"^\s*-?\s*RTR-CONFIRMED\s+(RTR-\d+)\s+(BLOCK|HIGH|MED)\b")
_REJECTED_RE = re.compile(r"^\s*-?\s*RTR-REJECTED\s+(RTR-\d+)\s+(\S+:\d+)\s+\"[^\"]+\"")
_FILED_RE = re.compile(r"^\s*(?:[-*]\s*)?FINDING\s+(BLOCK|HIGH|MED|LOW)\s+\S+\s+RV-\d+\b")
_REJECTED_ANY_RE = re.compile(r"^\s*-?\s*RTR-REJECTED\s+(RTR-\d+)\b")


def redteam_findings(task_dir) -> Findings:
    task_dir = Path(task_dir)
    head, out = _head_sha(task_dir)
    if out:
        return out
    rp = task_dir / REDTEAM_FILE
    if not rp.is_file():
        return [("redteam-missing", f"{REDTEAM_FILE} missing")]
    challenges: dict[str, str] = {}
    for ln in rp.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _CHALLENGE_RE.match(ln)
        if m:
            challenges[m.group(3)] = m.group(1)
    fp = task_dir / FINDINGS_FILE
    sec = _section(fp.read_text(encoding="utf-8", errors="replace"), head) if fp.is_file() else ""
    disp: dict[str, list[str]] = {}
    for ln in sec.splitlines():
        m = _CONFIRMED_RE.match(ln)
        if m:
            disp.setdefault(m.group(1), []).append("confirmed")
            continue
        m = _REJECTED_ANY_RE.match(ln)
        if m:
            good = _REJECTED_RE.match(ln) is not None
            disp.setdefault(m.group(1), []).append("rejected" if good else "rejected-bad")
    reach = pr_review._read_json(task_dir / REACH_FILE) or {}
    scope_txt = json.dumps(pr_review._read_json(task_dir / pr_review.SCOPE_FILE) or {})
    for rtr, cat in challenges.items():
        d = disp.get(rtr, [])
        if not d:
            out.append(("undispositioned", f"{rtr}: no RTR-CONFIRMED / RTR-REJECTED line under `## pr-review {head[:12]}`"))
        elif len(d) > 1:
            out.append(("multiple-dispositions", f"{rtr}: {len(d)} disposition lines"))
        elif d[0] == "rejected-bad":
            out.append(("rejected-malformed", f"{rtr}: RTR-REJECTED needs `<file:line> \"<quote>\"`"))
        elif d[0] == "confirmed" and cat in ("missed-reach", "missed-path"):
            src = f"redteam:{rtr}"
            in_reach = any(isinstance(i, dict) and i.get("source") == src for i in reach.get("items") or [])
            if not (in_reach or (cat == "missed-path" and src in scope_txt)):
                out.append(("confirmed-not-appended", f"{rtr}: confirmed {cat} but no `{src}` entry in {REACH_FILE} / pr-scope.json"))
        elif d[0] == "confirmed" and cat == "rv-missed":
            filed = any(_FILED_RE.match(ln) and re.search(re.escape(rtr) + r"(?!\d)", ln)
                        for ln in sec.splitlines())
            if not filed:
                out.append(("confirmed-not-filed", f"{rtr}: confirmed rv-missed but no `FINDING ... ({rtr})` line under `## pr-review {head[:12]}`"))
    for rtr in disp:
        if rtr not in challenges:
            out.append(("unknown-rtr", f"{rtr}: disposition for a challenge not in {REDTEAM_FILE}"))
    return out


# --------------------------------------------------------------------------------------------
# CLI entries (dispatched from pr_review.py)
# --------------------------------------------------------------------------------------------

def _run(args, label: str, fn) -> int:
    task_dir = Path(args.task).resolve()
    fs = pr_review.intake_findings(task_dir)
    if fs:
        for code, msg in fs:
            print(f"INTAKE-FINDING {code} {msg}")
        return 1
    fs = fn(task_dir)
    for code, msg in fs:
        print(f"{label.upper().replace('-CHECK', '')}-FINDING {code} {msg}")
    if not fs:
        print(f"{label} ok")
    return 1 if fs else 0


def cmd_testset_check(args) -> int:
    return _run(args, "testset-check", testset_findings)


def cmd_runs_check(args) -> int:
    return _run(args, "runs-check", runs_findings)


def cmd_rv_check(args) -> int:
    return _run(args, "rv-check", rv_findings)


def cmd_redteam_check(args) -> int:
    return _run(args, "redteam-check", redteam_findings)
