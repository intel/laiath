#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared per-test driver: run a test tool without fail-fast and report every test.

  python .laiath/scripts/per_test_run.py run --kind cargo|pytest|ctest -- <cmd ...>
  PYTHONPATH=.laiath/scripts python -m per_test_run run --kind pytest -- python -m pytest <paths>
  python .laiath/scripts/per_test_run.py compare <head.log> <base.log>

run:
  * cargo: inserts `--no-fail-fast` after `test`; pytest: adds `-v` (one more per `-q`, so test names print);
    ctest: adds `-V`.
    Fail-fast flags (cargo `--fail-fast`, pytest `-x`/`--exitfirst`/`--maxfail`, ctest `--stop-on-failure`)
    are refused: `PER-TEST-REFUSE <reason>`, exit 2, the child is not started.
    (pytest `-r<chars>` is not `-x`: `-rx` / `-rfEx` take the report chars as their value and are accepted.)
  * cargo names are binary-qualified: after a `Running <target> (<path>)` line the name is
    `<binary stem>::<test name>` (stem = file name of <path>, `-<hash>` and `.exe` removed), so the same test
    name in two binaries stays two entries; with no `Running` line seen the name is unchanged.
  * Child stdout+stderr is copied to stdout line by line as it arrives (flush per line; the child env gets
    PYTHONUNBUFFERED=1 so a python child streams too). After each parsed completion the driver prints
    `PER-TEST <name> PASS|FAIL|SKIP`. The driver prints nothing on a timer and has no wall-clock kill: its
    output moves only when the child's does.
  * Last line: `PER-TEST-SUMMARY total= pass= fail= skip= self_skip= verdict=PASS|FAIL failing=<a,b|->`.
    `self_skip` counts the runtime skips among `skip` (pytest SKIPPED, ctest Skipped); validation_status treats
    `self_skip>0` as env-skipped. Exit 0 iff fail == 0 and total > 0 and the child exit code is 0 (a non-zero child exit with no parsed
    failure is FAIL with failing=child-exit:<rc>). There is no allowed-failure list.

compare: reads the PER-TEST lines of two logs and labels each HEAD failure NEW-FAIL or ALSO-FAILS-AT-BASE.
  Diagnosis only: always exit 0, never changes a verdict (a test that also fails at base is not excused).
"""
import argparse
import os
import re
import subprocess
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# --- argv policy ---------------------------------------------------------------------------------

# pytest options whose next argument is a value (never a flag cluster)
_PYTEST_VALUE_OPTS = {"-k", "-m", "-p", "-c", "-o", "-n", "--rootdir", "--junitxml", "--basetemp"}


def _before_dd(cmd: list) -> list:
    """Indices of cmd elements before the first `--`."""
    return list(range(cmd.index("--") if "--" in cmd else len(cmd)))


def _pytest_flags(cmd: list) -> list:
    """Option-looking args before `--`, skipping values of options that take one."""
    out, skip = [], False
    for i in _before_dd(cmd):
        a = cmd[i]
        if skip:
            skip = False
            continue
        if a in _PYTEST_VALUE_OPTS:
            skip = True
            continue
        if a.startswith("-") and a != "-":
            out.append(a)
    return out


def _short_cluster_has_x(a: str) -> bool:
    """True when a single-dash cluster (`-vx`, `-xq`) carries the -x flag. A value-taking letter ends the
    flags: `-rx` / `-rfEx` is -r with the report chars `x` / `fEx` as its attached value, not -x."""
    if not re.fullmatch(r"-[A-Za-z]+", a):
        return False
    for ch in a[1:]:
        if ch in "rkmpconW":
            return False
        if ch == "x":
            return True
    return False


def _stem(a: str) -> str:
    return re.sub(r"\.exe$", "", os.path.basename(a).lower())


def _find(cmd: list, names: set, start: int = 1) -> int:
    for i in range(start, len(cmd)):
        if cmd[i] == "--":
            break
        if _stem(cmd[i]) in names:
            return i
    return -1


def _insert_at(cmd: list, idx: int, flag: str) -> list:
    if idx < 0:  # tool token not found: before `--`, else at the end
        idx = cmd.index("--") - 1 if "--" in cmd else len(cmd) - 1
    return cmd[: idx + 1] + [flag] + cmd[idx + 1:]


def prepare(kind: str, cmd: list):
    """Return (child_cmd, None) or (None, refusal reason)."""
    if not cmd:
        return None, "no child command after --"
    if kind == "cargo":
        flags = [cmd[i] for i in _before_dd(cmd)]
        if "--fail-fast" in flags:
            return None, "cargo --fail-fast stops at the first failing test binary; this driver runs every test"
        ti = -1
        for i in _before_dd(cmd):
            if i >= 1 and cmd[i] == "test":
                ti = i
                break
        if ti < 0:
            return None, "cargo command has no `test` subcommand"
        if "--no-fail-fast" not in flags:
            cmd = cmd[: ti + 1] + ["--no-fail-fast"] + cmd[ti + 1:]
        return cmd, None
    if kind == "pytest":
        for a in _pytest_flags(cmd):
            if a in ("-x", "--exitfirst") or a == "--maxfail" or a.startswith("--maxfail="):
                return None, f"pytest {a} stops at the first failure; this driver runs every test"
            if _short_cluster_has_x(a):
                return None, f"pytest {a} contains -x (stop at the first failure); this driver runs every test"
        # net verbosity: each -v/--verbose adds 1, each -q/--quiet takes 1; per-test lines need >= 1, so a
        # `-q` in the command gets one extra -v (pytest `-q -v` is the default dot output, no test names)
        net = 0
        for a in _pytest_flags(cmd):
            if a in ("--verbose", "--quiet"):
                net += 1 if a == "--verbose" else -1
            elif re.fullmatch(r"-[A-Za-z]+", a):
                for ch in a[1:]:
                    if ch in "rkmpconW":
                        break
                    net += (ch == "v") - (ch == "q")
        if net < 1:
            cmd = _insert_at(cmd, _find(cmd, {"pytest", "py.test"}), "-" + "v" * (1 - net))
        return cmd, None
    if kind == "ctest":
        flags = [cmd[i] for i in _before_dd(cmd)]
        if "--stop-on-failure" in flags:
            return None, "ctest --stop-on-failure stops at the first failure; this driver runs every test"
        if not any(a in ("-V", "-VV", "--verbose", "--extra-verbose") for a in flags):
            cmd = _insert_at(cmd, _find(cmd, {"ctest"}), "-V")
        return cmd, None
    return None, f"unknown kind {kind}"


# --- line parsers: each returns ("done", name, PASS|FAIL|SKIP) / ("pending", name) / None --------

_CARGO_DONE = re.compile(r"^test (.+?) \.\.\. (ok|FAILED|ignored)\b")
_CARGO_OPEN = re.compile(r"^test (.+?) \.\.\. ")
_CARGO_RUNNING = re.compile(r"^\s*Running\s+.*?\((.+)\)\s*$")
_CARGO_TAIL = re.compile(r"^(ok|FAILED|ignored)(?:, .*)?$")
_CARGO_MAP = {"ok": "PASS", "FAILED": "FAIL", "ignored": "SKIP"}

_PYTEST_ST = r"(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)"
_PYTEST_DONE = re.compile(r"^(\S+::.+?)\s+" + _PYTEST_ST + r"(?:\s+\(.*\))?(?:\s+\[\s*\d+%\])?\s*$")
_PYTEST_OPEN = re.compile(r"^(\S+::\S.*)$")
_PYTEST_TAIL = re.compile(r"^" + _PYTEST_ST + r"(?:\s+\(.*\))?(?:\s+\[\s*\d+%\])?\s*$")
_PYTEST_MAP = {"PASSED": "PASS", "FAILED": "FAIL", "ERROR": "FAIL", "SKIPPED": "SKIP", "XFAIL": "SKIP", "XPASS": "PASS"}

_CTEST_DONE = re.compile(
    r"Test\s+#\d+:\s+(\S+)\s+\.+\s*(?:\*\*\*)?(Passed|Failed|Not Run|Timeout|Exception|Skipped|Disabled)")
_CTEST_MAP = {"Passed": "PASS", "Failed": "FAIL", "Not Run": "SKIP", "Timeout": "FAIL",
              "Exception": "FAIL", "Skipped": "SKIP", "Disabled": "SKIP"}


class Parser:
    def __init__(self, kind: str):
        self.kind = kind
        self.pending = None  # test name whose result sits on a later line (split line)
        self.binary = None  # cargo: stem of the latest `Running <target> (<path>)` binary, prefixed to names
        self.raw = None  # the runner's own status token of the latest completion (before the PASS|FAIL|SKIP map)

    def _q(self, name: str) -> str:
        return f"{self.binary}::{name}" if self.binary else name

    def feed(self, line: str):
        """Return (name, status) for a completion on this line, else None."""
        k = self.kind
        self.raw = None
        if k == "cargo":
            m = _CARGO_RUNNING.match(line)
            if m:
                stem = re.sub(r"\.exe$", "", os.path.basename(m.group(1).replace("\\", "/")))
                self.binary = re.sub(r"-[0-9a-f]{8,}$", "", stem)
                self.pending = None
                return None
            if line.startswith("   Doc-tests "):
                crate = line.split()[1] if len(line.split()) > 1 else ""
                self.binary = f"doc-{crate}" if crate else None
                self.pending = None
                return None
            m = _CARGO_DONE.match(line)
            if m:
                self.pending = None
                self.raw = m.group(2)
                return self._q(m.group(1)), _CARGO_MAP[m.group(2)]
            if self.pending:
                m = _CARGO_TAIL.match(line.strip())
                if m:
                    name, self.pending = self.pending, None
                    self.raw = m.group(1)
                    return self._q(name), _CARGO_MAP[m.group(1)]
            m = _CARGO_OPEN.match(line)
            self.pending = m.group(1) if m else self.pending
            return None
        if k == "pytest":
            m = _PYTEST_DONE.match(line)
            if m:
                self.pending = None
                self.raw = m.group(2)
                return m.group(1), _PYTEST_MAP[m.group(2)]
            if self.pending:
                m = _PYTEST_TAIL.match(line.strip())
                if m:
                    name, self.pending = self.pending, None
                    self.raw = m.group(1)
                    return name, _PYTEST_MAP[m.group(1)]
            m = _PYTEST_OPEN.match(line)
            self.pending = m.group(1).split()[0] if m else self.pending
            return None
        m = _CTEST_DONE.search(line)
        if m:
            self.raw = m.group(2)
            return m.group(1), _CTEST_MAP[m.group(2)]
        return None


# --- run -----------------------------------------------------------------------------------------

def _emit(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _popen(child: list, env: dict):
    return subprocess.Popen(child, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=env)


def _spawn(child: list, env: dict):
    """Start the child. A bare `python` / `python3` argv[0] that the OS cannot start (Windows: CreateProcess
    finds a dead App Execution Alias such as another profile's WindowsApps\\python3.exe on PATH before the shell's
    own python3) falls back to the interpreter running this driver, with a PER-TEST-NOTE line."""
    try:
        return _popen(child, env)
    except OSError as e:
        a0 = child[0]
        if os.path.basename(a0) != a0 or _stem(a0) not in ("python", "python3") or not sys.executable:
            raise
        _emit(f"PER-TEST-NOTE cannot start child {a0} ({e}); using this driver's interpreter {sys.executable}")
        return _popen([sys.executable] + child[1:], env)


def cmd_run(kind: str, cmd: list) -> int:
    child, why = prepare(kind, cmd)
    if child is None:
        _emit(f"PER-TEST-REFUSE {why}")
        return 2
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"  # a python child streams its lines instead of block-buffering them
    try:
        proc = _spawn(child, env)
    except OSError as e:
        _emit(f"PER-TEST-REFUSE cannot start child {child[0]}: {e}")
        return 2
    parser = Parser(kind)
    total = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    self_skip = 0  # runtime skips (pytest SKIPPED, ctest Skipped); static ones (ignored, XFAIL, Not Run, Disabled) are not
    failing = []
    for raw in iter(proc.stdout.readline, b""):
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        _emit(line)
        got = parser.feed(line)
        if got:
            name, status = got
            total[status] += 1
            if parser.raw in ("SKIPPED", "Skipped"):
                self_skip += 1
            if status == "FAIL":
                failing.append(name)
            _emit(f"PER-TEST {name} {status}")
    rc = proc.wait()
    n = sum(total.values())
    if total["FAIL"] == 0 and rc != 0:
        failing = [f"child-exit:{rc}"]
    ok = total["FAIL"] == 0 and n > 0 and rc == 0
    if n == 0:
        _emit(f"PER-TEST-NOTE no test line was parsed from the child output (child exit {rc})")
    _emit(f"PER-TEST-SUMMARY total={n} pass={total['PASS']} fail={total['FAIL']} skip={total['SKIP']} "
          f"self_skip={self_skip} verdict={'PASS' if ok else 'FAIL'} failing={','.join(failing) if failing else '-'}")
    return 0 if ok else 1


# --- compare -------------------------------------------------------------------------------------

_LOG_LINE = re.compile(r"^\s*PER-TEST (.+) (PASS|FAIL|SKIP)\s*$")


def _failures(path: str) -> list:
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = _LOG_LINE.match(line.rstrip("\r\n"))
                if m and m.group(2) == "FAIL" and m.group(1) not in out:
                    out.append(m.group(1))
    except OSError as e:
        _emit(f"PER-TEST-DIFF-WARN cannot read {path}: {e}")
    return out


def cmd_compare(head: str, base: str) -> int:
    base_fail = set(_failures(base))
    new = also = 0
    for name in _failures(head):
        if name in base_fail:
            also += 1
            _emit(f"PER-TEST-DIFF {name} ALSO-FAILS-AT-BASE")
        else:
            new += 1
            _emit(f"PER-TEST-DIFF {name} NEW-FAIL")
    _emit(f"PER-TEST-DIFF-SUMMARY new={new} also_at_base={also} note=diagnosis-only")
    return 0


def main(argv: list) -> int:
    dd = argv.index("--") if "--" in argv else len(argv)
    left, cmd = argv[:dd], argv[dd + 1:]
    ap = argparse.ArgumentParser(prog="per_test_run", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="sub", required=True)
    r = sub.add_parser("run", help="run a test command without fail-fast, report every test")
    r.add_argument("--kind", required=True, choices=["cargo", "pytest", "ctest"])
    c = sub.add_parser("compare", help="label HEAD failures against a base log (diagnosis only)")
    c.add_argument("head_log")
    c.add_argument("base_log")
    a = ap.parse_args(left)
    if a.sub == "run":
        return cmd_run(a.kind, cmd)
    return cmd_compare(a.head_log, a.base_log)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
