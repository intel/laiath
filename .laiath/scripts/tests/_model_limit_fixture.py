# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared fixture of the model-limit tests (decision d-mld-shared-fixture).

A synthetic git repo under a tmp dir holds a testset with a 2c MCQ case (`V15`, exit 1, 7/12) carrying a
`model_limit:` block and its 2b parity case (`V10`, exit 0). The cases run `ml_driver.py`, which prints the MCQ line
contract of plan.md 13.1 A2 (`MCQ-ROW`, `MCQ-SUMMARY`, `ORACLE-PROVENANCE`) and stands in for the real 2c driver. Every
record is written by `validation_status.py run` / `oracle-run`; variants are set by `variant-<c|o|b>.txt` files in the
repo (not a case dep, so they never stale a record). Every spawned process is one bounded script call: no loops, no
re-invocation.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

SCRIPTS = Path(__file__).resolve().parent.parent
SCRIPT = SCRIPTS / "validation_status.py"
PY = Path(sys.executable).as_posix()
CASE_2C, CASE_2B = "V15", "V10"

DRIVER_SRC = '''\
import os
import sys

mode = sys.argv[1]
GOLD = "ABCDABCDABCD"
WRONG = {1, 4, 7, 9, 10}  # 5 wrong of 12 -> 7/12


def variant(name):
    p = "variant-%s.txt" % name
    if not os.path.exists(p):
        return {}
    return dict(t.split("=", 1) if "=" in t else (t, "1") for t in open(p).read().split())


def nxt(letter):
    return chr((ord(letter) - 65 + 1) % 4 + 65)


def rows(v):
    wrong = set() if "pass" in v else WRONG
    out = []
    for i, g in enumerate(GOLD):
        q = "q%d" % (i + 1)
        pred = nxt(g) if i in wrong else g
        if v.get("flip") == q:
            pred = nxt(pred)
        if v.get("nopred") == q:
            pred = "-"
        out.append((q, pred, g, "length" if v.get("finish") == q else "stop", "1" if v.get("marker") == q else "0"))
    return out


if mode == "b":
    print("2b parity case")
    sys.exit(1 if "fail" in variant("b") else 0)
v = variant(mode)
r = rows(v)
if "rows" in v:
    r = r[: int(v["rows"])]
for q, pred, gold, finish, marker in r:
    print("MCQ-ROW q=%s pred=%s gold=%s finish=%s marker=%s" % (q, pred, gold, finish, marker))
correct = sum(1 for x in rows(v) if x[1] == x[2])
print("MCQ-SUMMARY correct=%d total=12 n_error=%s f1_samples=%s" % (correct, v.get("err", "0"), v.get("f1", "80")))
if mode == "o":
    print("ORACLE-PROVENANCE model_id=%s prompt_source=%s proxy=%s" % (
        v.get("model", "hf/test-model"), v.get("src", "hf-chat-template"), v.get("proxy", "0")))
    sys.exit(int(v.get("rc", "0")))
sys.exit(0 if correct >= 9 else 1)
'''


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8", check=True)


def run_vs(repo: Path, *args: str, env_extra: dict | None = None) -> tuple[int, str, str]:
    env = os.environ.copy()
    env.setdefault("LAIATH_CAPTURE_BUDGET", "5")
    for key in ("LAIATH_VALIDATION_BASE", "LAIATH_HEADLESS_GOAL", "LAIATH_GPU_EXEC", "LAIATH_GPU_MACHINE",
                "LAIATH_GPU_PROBE", "LAIATH_GPU_EXPECT", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS",
                "LAIATH_GPU_RECOVER", "LAIATH_SUBTASKS_FILE"):
        env.pop(key, None)
    env.update(env_extra or {})
    proc = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=repo, capture_output=True, text=True,
                          env=env, encoding="utf-8")
    return proc.returncode, proc.stdout, proc.stderr


def _case(cid: str, cmd: str, dep: str, **extra) -> dict:
    return {
        "id": cid, "title": "t", "provenance": {"pool": "new", "pid": f"harness/unit/{cid}", "anchors": []},
        "new": True, "prompt_source": "new — test fixture", "tier": "smoke", "est_min": 1,
        "run": {"cmd": cmd}, "pass": "exit 0", "deps": [dep], **extra,
    }


def default_block() -> dict:
    return {"parity_case": CASE_2B, "floor": 9,
            "oracle": {"cmd": f"'{PY}' ml_driver.py o", "model_id": "hf/test-model"}}


def testset_doc(block: object = "default", proxy_2b: bool = False, machine: str = "local") -> dict:
    c2 = _case(CASE_2C, f"'{PY}' ml_driver.py c", "c.txt", machine=machine)
    if block == "default":
        c2["model_limit"] = default_block()
    elif block is not None:
        c2["model_limit"] = block
    c1 = _case(CASE_2B, f"'{PY}' ml_driver.py b", "b.txt", **({"proxy": True} if proxy_2b else {}))
    return {"schema": "validation-testset/v1", "task": "t", "task_type": ["MAINT"],
            "target": {"model": "n/a", "gguf": "n/a", "profiles": []}, "deps": ["nope-this-path-does-not-exist/**"],
            "deps_exclude": [], "coverage": [], "mandatory": {}, "cases": [c2, c1]}


def write_testset(task: Path, doc: dict) -> None:
    (task / "validation-testset.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True),
                                                  encoding="utf-8")


def make_task(tmp_path: Path, block: object = "default", proxy_2b: bool = False, machine: str = "local",
              variants: dict | None = None) -> tuple[Path, Path]:
    """-> (repo, task_dir): a committed repo; nothing has run yet. `variants` = {"c": "flip=q3", ...}."""
    repo = tmp_path / "repo"
    (repo / ".laiath").mkdir(parents=True)
    for args in (("init", "-q"), ("config", "core.fsmonitor", "false"), ("config", "user.email", "t@e.com"),
                 ("config", "user.name", "t")):
        git(repo, *args)
    task = repo / ".laiath" / "tasks" / "ml-task"
    task.mkdir(parents=True)
    write_testset(task, testset_doc(block, proxy_2b, machine))
    (repo / "ml_driver.py").write_text(DRIVER_SRC, encoding="utf-8")
    for n in ("c.txt", "b.txt"):
        (repo / n).write_text("v1\n", encoding="utf-8")
    set_variants(repo, variants or {})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "v1")
    return repo, task


def set_variants(repo: Path, variants: dict) -> None:
    """Write `variant-<name>.txt` (an empty string removes nothing: it writes an empty variant)."""
    for name, text in variants.items():
        (repo / f"variant-{name}.txt").write_text(text, encoding="utf-8")


def run_case(repo: Path, task: Path, cid: str) -> tuple[int, str, str]:
    return run_vs(repo, "run", str(task), cid)


def oracle_run(repo: Path, task: Path, *extra: str) -> tuple[int, str, str]:
    return run_vs(repo, "oracle-run", str(task), CASE_2C, *extra)


def prepare(tmp_path: Path, *, block: object = "default", proxy_2b: bool = False, variants: dict | None = None,
            run_2b: bool = True, do_oracle: bool = True, expect_fail: bool = True) -> tuple[Path, Path]:
    """The whole honest flow up to the accept: 2c FAIL, 2b run, oracle-run. Each step is asserted."""
    repo, task = make_task(tmp_path, block, proxy_2b, variants=variants)
    rc, out, err = run_case(repo, task, CASE_2C)
    assert (f"{CASE_2C} FAIL" in out) == expect_fail, ("2c outcome", rc, out, err)
    if run_2b:
        run_case(repo, task, CASE_2B)
    if do_oracle:
        rc, out, err = oracle_run(repo, task)
        want_rc = 1 if "rc=" in str((variants or {}).get("o", "")) else 0  # a non-zero oracle exit: oracle-run records it, exits 1
        assert rc == want_rc and "ORACLE-RUN" in out, ("oracle-run", rc, out, err)
    return repo, task


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def latest_record(task: Path, cid: str) -> dict:
    """The newest run record of `cid` over the committed and the pending file."""
    recs = [r for n in ("validation-runs.jsonl", "validation-pending.jsonl")
            for r in read_jsonl(task / n) if r.get("case") == cid]
    return sorted(recs, key=lambda r: r.get("timestamp", ""))[-1]


def oracle_log(task: Path) -> str:
    return read_jsonl(task / "oracle-runs.jsonl")[-1]["log"]


def accept(repo: Path, task: Path, evidence: str | None = None, key: str = f"model-limit:{CASE_2C}"
           ) -> tuple[int, str, str]:
    return run_vs(repo, "integrity", str(task), "--accept", key, "--reason",
                  "fixture accept of the model limit", "--oracle-evidence", evidence or oracle_log(task))


def status(repo: Path, task: Path) -> dict:
    run_vs(repo, "build", str(task))
    return json.loads((task / "validation-status.json").read_text(encoding="utf-8"))


def entry(st: dict, cid: str) -> dict:
    for slugs in st["taxonomy"].values():
        for entries in slugs.values():
            for e in entries:
                if e["id"] == cid:
                    return e
    raise KeyError(cid)
