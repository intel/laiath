# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Mutation check for the option-pipeline hooks (item (b)).

Applies the single-point mutants of `selfcheck_mutants_table.py` to a scratch copy of the library and hooks, runs the
tests against each mutant in stages, and reports which mutants survive.

  python selfcheck_mutate.py check                       # every mutant applies exactly once (fast, used by the unit test)
  python selfcheck_mutate.py run --work DIR [--jobs 6] [--only C01,A03] [--out mutation-report.md] [--json run.json]
  python selfcheck_mutate.py list

Stages (a mutant is killed by the first stage that fails or times out):
  1 existing    the option-pipeline test files that existed before the self-check (lib, stop, auq, conduct, bash_writes,
                audit, schemas, fixtures)
  2 model       the seeded model traces of `selfcheck_run.py` (first divergence stops the stage)
  3 killers     `test_option_pipeline_selfcheck_killers.py`: one test per survivor of stages 1 and 2 (TDD additions)
The scratch directory is created under --work (inside the repository, never /tmp) and removed afterwards. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import selfcheck_mutants_table as T  # noqa: E402

REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", ".."))
# HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
FILES = {"lib": "_option_pipeline.py", "auq": "option-pipeline-auq.py", "stop": "stop-gate.py",
         "conduct": "option-pipeline-conduct.py", "gate": "protected-path-gate.py"}
EXISTING = ("test_option_pipeline_lib.py", "test_option_pipeline_stop_hook.py", "test_option_pipeline_auq_hook.py",
            "test_option_pipeline_conduct_hook.py", "test_option_pipeline_bash_writes.py", "test_option_pipeline_audit.py",
            "test_option_pipeline_schemas.py", "test_option_pipeline_fixtures.py", "test_option_pipeline_scan_limits_and_texts.py",
            "test_option_pipeline_gate_k44.py")
KILLERS = "test_option_pipeline_selfcheck_killers.py"
# the hooks tree relative to the repository root, derived from this file's location (this CLI copies the whole tree, tests
# included, into a scratch directory; the unit tests only use its pure helpers)
HOOKS_REL = os.path.relpath(os.path.normpath(os.path.join(HERE, "..", "..", "..")), REPO)
TESTS_REL = os.path.join(HOOKS_REL, "tests", "option_pipeline")
COPIES = ((".laiath/schemas/option-pipeline", ".laiath/schemas/option-pipeline"),
          ("docs/harness/option-pipeline-v2.md", "docs/harness/option-pipeline-v2.md"),
          ("docs/harness/modules", "docs/harness/modules"),
          (".laiath/scripts/option_pipeline_audit.py", ".laiath/scripts/option_pipeline_audit.py"),
          (".laiath/scripts/decide.py", ".laiath/scripts/decide.py"),       # R3-rework-1: the CLI V4 killers record with it
          (".claude/commands/laiath/auto-decide.md", ".claude/commands/laiath/auto-decide.md"),
          (".claude/settings.json", ".claude/settings.json"),
          (".gitignore", ".gitignore"),
          # read by the conduct-hook text tests (CLAUDE.md, AGENTS.md, rules, and the agent texts)
          ("CLAUDE.md", "CLAUDE.md"), ("AGENTS.md", "AGENTS.md"), (".claude/rules", ".claude/rules"),
          (".claude/agents", ".claude/agents"))
STAGE_TIMEOUT = 150


def hook_path(root, target):
    return os.path.join(root, HOOKS_REL, FILES[target])


def build_base(dest):
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(os.path.join(REPO, HOOKS_REL), os.path.join(dest, HOOKS_REL), ignore=ign)
    for src, dst in COPIES:
        s, d = os.path.join(REPO, src), os.path.join(dest, dst)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if os.path.isdir(s):
            shutil.copytree(s, d, ignore=ign)
        else:
            shutil.copy2(s, d)


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return f.read()


def write(p, text):
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def applicable(root):
    """Problems of the mutant table against the files under `root` (empty when every mutant applies exactly once)."""
    src = {k: read(hook_path(root, k)) for k in FILES}
    bad, ids = [], set()
    for mid, _rules, target, old, new, _note, nth in T.M:
        if mid in ids:
            bad.append((mid, "duplicate id"))
        ids.add(mid)
        n = src[target].count(old)
        if old == new:
            bad.append((mid, "no-op"))
        elif nth == 1 and n != 1:
            bad.append((mid, "old text occurs %d times" % n))
        elif nth > n:
            bad.append((mid, "occurrence %d of %d" % (nth, n)))
    return bad


def apply_mutant(text, old, new, nth):
    idx = -1
    for _ in range(nth):
        idx = text.index(old, idx + 1)
    return text[:idx] + new + text[idx + len(old):]


def env_for(root):
    env = dict(os.environ)
    for k in ("LAIATH_HOOK_SNAPSHOT_DIR", "LAIATH_HOOK_SNAPSHOT_OWNER_PID", "LAIATH_HEADLESS_GOAL", "OPTION_PIPELINE_BYPASS",
              "LAIATH_HOOK_FAULT", "CLAUDE_PROJECT_DIR"):
        env.pop(k, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(root, "hook-errors.jsonl")
    return env


def run_py(root, args, cwd, timeout):
    try:
        p = subprocess.run([sys.executable] + args, cwd=cwd, env=env_for(root), capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def stages(root, model_seeds, with_killers=True, killers_only=False):
    """Yield (stage, name, argv, cwd) in order for the tree under `root`."""
    tdir = os.path.join(root, TESTS_REL)
    if not killers_only:
        for t in EXISTING:
            yield "existing", t, [t], tdir
        yield "model", "selfcheck_run first %s" % model_seeds, [os.path.join("selfcheck", "selfcheck_run.py"), "first", "--seeds", model_seeds], tdir
    if with_killers and os.path.exists(os.path.join(tdir, "selfcheck", KILLERS)):
        yield "killers", KILLERS, [os.path.join("selfcheck", KILLERS)], tdir


FAIL_RE = re.compile(r"^(?:FAIL|ERROR): (\S+) \(([^)]+)\)", re.M)


def failing_ids(name, out):
    """Test ids (`module.Class.method`) that failed in a unittest output, or the model seed that diverged."""
    stem = name[:-3] if name.endswith(".py") else name
    ids = []
    for _m, qual in FAIL_RE.findall(out):
        ids.append(qual.replace("__main__.", stem + ".", 1))
    mm = re.search(r"seed (\d+) diverges", out)
    if mm:
        ids.append("selfcheck_run.first:seed=%s" % mm.group(1))
    return ids[:8]


def run_stages(root, model_seeds, with_killers=True, killers_only=False):
    """(None, "", []) when every stage passes, else (stage, name, failing test ids) of the first failing one."""
    for stage, name, argv, cwd in stages(root, model_seeds, with_killers, killers_only):
        rc, out = run_py(root, argv, cwd, STAGE_TIMEOUT)
        if rc != 0:
            return stage, name + (" (timeout)" if rc == 124 else ""), failing_ids(name, out)
    return None, "", []


_WORK = {}


def _init(base, work, model_seeds, killers_only=False):
    _WORK["root"] = os.path.join(work, "w%d" % os.getpid())
    shutil.copytree(base, _WORK["root"])
    _WORK["seeds"] = model_seeds
    _WORK["killers_only"] = killers_only


def _one(row):
    mid, rules, target, old, new, note, nth = row
    root = _WORK["root"]
    path = hook_path(root, target)
    orig = read(path)
    t0 = time.time()
    try:
        write(path, apply_mutant(orig, old, new, nth))
        stage, name, ids = run_stages(root, _WORK["seeds"], True, _WORK["killers_only"])
    finally:
        write(path, orig)
    return {"id": mid, "rules": list(rules), "target": target, "note": note, "killed_by": stage, "killer": name, "fail_ids": ids,
            "s": round(time.time() - t0, 1)}


def cmd_run(a):
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    base = os.path.join(work, "base")
    if os.path.exists(base):
        shutil.rmtree(base)
    build_base(base)
    bad = applicable(base)
    if bad:
        print("mutant table does not apply:", bad)
        return 2
    # baseline: the unmutated copy must pass every stage
    probe = os.path.join(work, "baseline")
    shutil.copytree(base, probe)
    stage, name, _ids = run_stages(probe, a.model_seeds, True, a.killers_only)
    shutil.rmtree(probe, ignore_errors=True)
    if stage:
        print("baseline is red at %s: %s" % (stage, name))
        shutil.rmtree(base, ignore_errors=True)
        return 2
    rows = [r for r in T.M if not a.only or r[0] in a.only.split(",")]
    results = []
    t0 = time.time()
    try:
        with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init, initargs=(base, work, a.model_seeds, a.killers_only)) as ex:
            for res in ex.map(_one, rows, chunksize=1):
                results.append(res)
                if not a.quiet:
                    print("%-4s %-9s %s" % (res["id"], res["killed_by"] or "SURVIVED", res["killer"]), flush=True)
    finally:
        for d in os.listdir(work):
            shutil.rmtree(os.path.join(work, d), ignore_errors=True)
        try:
            os.rmdir(work)
        except OSError:
            pass
    if a.json:
        write(a.json, json.dumps({"results": results, "elapsed_s": round(time.time() - t0)}, indent=1))
    text = report(results, time.time() - t0)
    if a.out:
        write(a.out, text)
    print(text[:3000])
    return 0


def dispositions():
    path = os.path.join(HERE, "mutant_dispositions.json")
    try:
        return json.loads(read(path))
    except (OSError, ValueError):
        return {}


def report(results, elapsed, notes=None):
    notes = dispositions() if notes is None else notes
    killed = [r for r in results if r["killed_by"]]
    surv = [r for r in results if not r["killed_by"]]
    by_stage = {}
    for r in killed:
        by_stage[r["killed_by"]] = by_stage.get(r["killed_by"], 0) + 1
    lines = ["# Mutation report", "", "%d mutants, %d killed, %d survived (%.0f s)." % (len(results), len(killed), len(surv), elapsed), "",
             "Killed by stage: " + ", ".join("%s=%d" % kv for kv in sorted(by_stage.items())), "",
             "## Survivors", ""]
    if not surv:
        lines.append("none")
    else:
        lines += ["| id | rules | file | change | disposition |", "|---|---|---|---|---|"]
        for r in surv:
            lines.append("| %s | %s | %s | %s | %s |" % (r["id"], " ".join(r["rules"]), r["target"], r["note"],
                                                         notes.get(r["id"], "**UNDISPOSED: add a test or a reason**")))
    lines += ["", "## All mutants", "", "| id | rules | target | change | killed by | first failing test |", "|---|---|---|---|---|---|"]
    for r in results:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (r["id"], " ".join(r["rules"]), r["target"], r["note"], r["killed_by"] or "SURVIVED",
                                                     (r.get("fail_ids") or [r["killer"]])[0] if r["killed_by"] else ""))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    sp.add_parser("list")
    g = sp.add_parser("report", help="merge run json files (later files override earlier ones by mutant id) into one report")
    g.add_argument("--json", nargs="+", required=True)
    g.add_argument("--out", required=True)
    r = sp.add_parser("run")
    r.add_argument("--work", required=True)
    r.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) - 1))
    r.add_argument("--only")
    r.add_argument("--out")
    r.add_argument("--json")
    r.add_argument("--model-seeds", default="0:44")
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--killers-only", action="store_true", help="re-test known survivors against the killer tests only")
    a = ap.parse_args(argv)
    if a.cmd == "report":
        merged, elapsed = {}, 0
        for f in a.json:
            d = json.loads(read(f))
            elapsed += d.get("elapsed_s", 0)
            for row in d["results"]:
                merged[row["id"]] = row
        order = [m[0] for m in T.M]
        rows = [merged[i] for i in order if i in merged]
        write(a.out, report(rows, elapsed))
        print("%d mutants merged" % len(rows))
        return 0
    if a.cmd == "list":
        for row in T.M:
            print(row[0], " ".join(row[1]), row[2], row[5])
        return 0
    if a.cmd == "check":
        bad = applicable(REPO)
        for b in bad:
            print("BAD", b)
        print("%d mutants, %d problems" % (len(T.M), len(bad)))
        return 1 if bad else 0
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
