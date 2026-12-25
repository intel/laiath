#!/usr/bin/env python
"""Stand-in for `cargo` (perf_vs_base.py C-INJECT LAIATH_PERF_CARGO). Test file only.

Exit 0 by default. FAKE_CARGO_FAIL=fetch -> a cargo offline/fetch error on stderr, exit 101.
FAKE_CARGO_FAIL=compile -> a rustc compile error, exit 101.
FAKE_CARGO_RECORD=<file> -> append one JSON line {cwd, argv} per call.
"""
import json
import os
import sys

rec = os.environ.get("FAKE_CARGO_RECORD")
if rec:
    with open(rec, "a", encoding="utf-8") as f:
        f.write(json.dumps({"cwd": os.getcwd(), "argv": sys.argv[1:]}) + "\n")

mode = os.environ.get("FAKE_CARGO_FAIL", "")
if mode == "fetch":
    sys.stderr.write(
        "error: failed to download from `https://index.crates.io/config.json`\n\n"
        "Caused by:\n  Could not resolve host: index.crates.io\n"
        "  (attempting to make an HTTP request, but --offline was specified)\n")
    sys.exit(101)
if mode == "compile":
    sys.stderr.write("error[E0425]: cannot find value `x` in this scope\n"
                     "error: could not compile `laiath-engine` due to 1 previous error\n")
    sys.exit(101)
sys.stderr.write("    Finished `release` profile [optimized] target(s)\n")
sys.exit(0)
