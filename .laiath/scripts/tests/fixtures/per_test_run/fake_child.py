#!/usr/bin/env python
"""Stand-in test tool for per_test_run.py (test file only). Spawns nothing; every wait below is bounded.

Config by env (argv is only recorded, because the driver inserts flags):
  FAKE_KIND=cargo|pytest|ctest   line shape to print
  FAKE_TESTS=a:pass,b:fail,c:skip   canned tests (pass|fail|skip), printed in order
  FAKE_EXIT=<int>                child exit code (default 0)
  FAKE_DELAY=<seconds>           sleep between lines (default 0)
                                 cargo: an entry `@bin:<path>` prints `     Running unittests src/lib.rs (<path>)`
  FAKE_SPLIT=1                   cargo only: print `test x ... <own output>` then a bare result line
  FAKE_RECORD=<file>             write argv (JSON) and PYTHONUNBUFFERED to this file at start
  FAKE_HOLD_AFTER_FIRST=<file>   after the FIRST test line (written with no flush), wait for this file to exist
                                 (bounded: FAKE_HOLD_MAX polls of 0.1 s, default 200) and only then write the rest
"""
import json
import os
import sys
import time

rec = os.environ.get("FAKE_RECORD")
if rec:
    with open(rec, "w", encoding="utf-8") as f:
        json.dump({"argv": sys.argv[1:], "unbuffered": os.environ.get("PYTHONUNBUFFERED")}, f)

kind = os.environ.get("FAKE_KIND", "cargo")
tests = [t.split(":") for t in os.environ.get("FAKE_TESTS", "").split(",") if t]
delay = float(os.environ.get("FAKE_DELAY", "0"))
hold = os.environ.get("FAKE_HOLD_AFTER_FIRST")
hold_max = int(os.environ.get("FAKE_HOLD_MAX", "200"))
n = len(tests)


def w(s: str) -> None:
    sys.stdout.write(s)  # deliberately no flush: the driver must make the child stream (PYTHONUNBUFFERED=1)


for i, (name, st) in enumerate(tests):
    if name == "@bin":  # cargo only: a `Running` line, st = the binary path; not a test
        w(f"     Running unittests src/lib.rs ({st})\n")
        continue
    if kind == "cargo":
        res = {"pass": "ok", "fail": "FAILED", "skip": "ignored"}[st]
        if os.environ.get("FAKE_SPLIT") == "1":
            w(f"test {name} ... captured output of {name}\n{res}\n")
        else:
            w(f"test {name} ... {res}\n")
    elif kind == "pytest":
        res = {"pass": "PASSED", "fail": "FAILED", "skip": "SKIPPED"}[st]
        w(f"fake/test_fake.py::{name} {res} [{(i + 1) * 100 // n:3d}%]\n")
    else:
        res = {"pass": "Passed", "fail": "***Failed", "skip": "***Not Run"}[st]
        w(f"{i + 1}/{n} Test #{i + 1}: {name} ........{'' if res.startswith('***') else '   '}{res}    0.01 sec\n")
    if i == 0 and hold:
        for _ in range(hold_max):
            if os.path.exists(hold):
                break
            time.sleep(0.1)
    if delay:
        time.sleep(delay)
sys.stdout.flush()
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
