#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Self-test of .laiath/scripts/per_test_run.py with fake children (plan.md K3, V03).

Prints `PASS: per-test: <row>` per row, ends `ALL SUITES OK: per-test`. Pure Python; the only processes
are the driver and one fake child per call (no recursion, no spawn loop); every wait is bounded.
"""
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
SCRIPTS = (HERE / "..").resolve()
SCRIPT = SCRIPTS / "per_test_run.py"
FAKE = str((HERE / "fixtures" / "per_test_run" / "fake_child.py").resolve())
PY = os.environ.get("PYTHON", sys.executable)
SUITE = "per-test"
FOUR = "t1:pass,t2:pass,t3:fail,t4:skip"


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def check(name: str, cond: bool, detail: object = "") -> None:
    if not cond:
        print(f"DETAIL: {detail}", file=sys.stderr)
    expect(bool(cond), f"{SUITE}: {name}")


def base_env(**extra: str) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONUNBUFFERED", None)  # the driver must be the one that sets it for the child
    for k in list(env):
        if k.startswith("FAKE_"):
            del env[k]
    env.update(extra)
    return env


def drive(kind: str, child_args: list, **env_extra: str) -> subprocess.CompletedProcess:
    cmd = [PY, str(SCRIPT), "run", "--kind", kind, "--", PY, FAKE] + child_args
    return subprocess.run(cmd, env=base_env(**env_extra), capture_output=True, text=True, encoding="utf-8",
                          timeout=60)


def summary(out: str) -> str:
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def tmp() -> Path:
    return Path(tempfile.mkdtemp(prefix="per_test_run_"))


def recorded(rec: Path) -> list:
    return json.loads(rec.read_text(encoding="utf-8"))["argv"]


def row_cargo_no_fail_fast() -> None:
    rec = tmp() / "argv.json"
    got = []
    r = drive("cargo", ["test", "-p", "x"], FAKE_KIND="cargo", FAKE_TESTS="t1:pass", FAKE_RECORD=str(rec))
    got.append((r.returncode == 0 and recorded(rec) == ["test", "--no-fail-fast", "-p", "x"], recorded(rec)))
    drive("cargo", ["test", "--no-fail-fast", "-p", "x"], FAKE_KIND="cargo", FAKE_TESTS="t1:pass",
          FAKE_RECORD=str(rec))
    got.append((recorded(rec).count("--no-fail-fast") == 1, recorded(rec)))  # not doubled
    drive("pytest", ["pytest", "tests/"], FAKE_KIND="pytest", FAKE_TESTS="t1:pass", FAKE_RECORD=str(rec))
    got.append((recorded(rec) == ["pytest", "-v", "tests/"], recorded(rec)))
    # -q cancels one -v (net verbosity 0 = dot output, no test names): the driver adds enough -v to reach 1
    for args, want in ((["pytest", "-q", "t/"], ["pytest", "-vv", "-q", "t/"]),
                       (["pytest", "-qq", "t/"], ["pytest", "-vvv", "-qq", "t/"]),
                       (["pytest", "-q", "-v", "t/"], ["pytest", "-v", "-q", "-v", "t/"]),
                       (["pytest", "-vv", "-q", "t/"], ["pytest", "-vv", "-q", "t/"])):
        drive("pytest", args, FAKE_KIND="pytest", FAKE_TESTS="t1:pass", FAKE_RECORD=str(rec))
        got.append((recorded(rec) == want, args, recorded(rec)))
    drive("ctest", ["ctest"], FAKE_KIND="ctest", FAKE_TESTS="t1:pass", FAKE_RECORD=str(rec))
    got.append((recorded(rec) == ["ctest", "-V"], recorded(rec)))
    check("cargo-no-fail-fast", all(g[0] for g in got), got)


def row_fail_fast_refused() -> None:
    cases = [
        ("pytest", ["pytest", "-x", "tests/"]),
        ("pytest", ["pytest", "--exitfirst"]),
        ("pytest", ["pytest", "--maxfail=2"]),
        ("pytest", ["pytest", "-xq"]),
        ("ctest", ["ctest", "--stop-on-failure"]),
        ("cargo", ["test", "--fail-fast"]),
    ]
    got = []
    for kind, args in cases:
        rec = tmp() / "argv.json"
        r = drive(kind, args, FAKE_KIND=kind, FAKE_TESTS="t1:pass", FAKE_RECORD=str(rec))
        got.append((r.returncode == 2 and "PER-TEST-REFUSE " in r.stdout and not rec.exists(), kind, args, r.stdout))
    # a -k value that contains an x is not a fail-fast flag
    r = drive("pytest", ["pytest", "-k", "x", "tests/"], FAKE_KIND="pytest", FAKE_TESTS="t1:pass")
    got.append((r.returncode == 0, "-k x", r.stdout))
    # -r<chars> takes the report chars as its value: -rx / -rfEx / -rA are not -x; -vx / -xv stay refused
    for args in (["pytest", "-rx", "tests/"], ["pytest", "-rfEx"], ["pytest", "-rA"], ["pytest", "-vrx"]):
        r = drive("pytest", args, FAKE_KIND="pytest", FAKE_TESTS="t1:pass")
        got.append((r.returncode == 0 and "PER-TEST-REFUSE" not in r.stdout, args, r.stdout))
    for args in (["pytest", "-vx"], ["pytest", "-xv"]):
        r = drive("pytest", args, FAKE_KIND="pytest", FAKE_TESTS="t1:pass")
        got.append((r.returncode == 2 and "PER-TEST-REFUSE " in r.stdout, args, r.stdout))
    # the driver has no allowed-failure option (DA-4, D10)
    main_text = SCRIPT.read_text(encoding="utf-8").split("def main(argv")[1]
    got.append(("--allow" not in main_text and "xfail" not in main_text.lower(), "allow option"))
    check("fail-fast-refused", all(g[0] for g in got), got)


def row_live_tee() -> None:
    release = tmp() / "release"
    cmd = [PY, str(SCRIPT), "run", "--kind", "cargo", "--", PY, FAKE, "test"]
    env = base_env(FAKE_KIND="cargo", FAKE_TESTS="t1:pass,t2:pass", FAKE_HOLD_AFTER_FIRST=str(release),
                   FAKE_HOLD_MAX="300")  # the fake child gives up waiting after 30 s
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8")
    q: queue.Queue = queue.Queue()

    def pump() -> None:
        for ln in p.stdout:
            q.put(ln.rstrip("\r\n"))
        q.put(None)

    threading.Thread(target=pump, daemon=True).start()
    seen, still_running = [], False
    try:
        for _ in range(2):  # the child's line and its PER-TEST line, while the child is still held
            seen.append(q.get(timeout=20))
        still_running = p.poll() is None
    except queue.Empty:
        pass
    finally:
        release.write_text("go", encoding="utf-8")
    rest = []
    try:
        while True:
            ln = q.get(timeout=30)
            if ln is None:
                break
            rest.append(ln)
    except queue.Empty:
        p.kill()
    p.wait(timeout=30)
    check("live-tee", seen == ["test t1 ... ok", "PER-TEST t1 PASS"] and still_running and rest
          and rest[-1].startswith("PER-TEST-SUMMARY total=2 pass=2"), (seen, still_running, rest))


def row_lines_and_summary() -> None:
    got = []
    for kind, args, ec in (("cargo", ["test"], 101), ("pytest", ["pytest"], 1), ("ctest", ["ctest"], 8)):
        r = drive(kind, args, FAKE_KIND=kind, FAKE_TESTS=FOUR, FAKE_EXIT=str(ec))
        pt = [ln for ln in r.stdout.splitlines() if ln.startswith("PER-TEST ")]
        nm = (lambda n: f"fake/test_fake.py::{n}") if kind == "pytest" else (lambda n: n)
        want = [f"PER-TEST {nm('t1')} PASS", f"PER-TEST {nm('t2')} PASS",
                f"PER-TEST {nm('t3')} FAIL", f"PER-TEST {nm('t4')} SKIP"]
        # the fake prints pytest SKIPPED (a runtime skip), cargo `ignored` and ctest `Not Run` (static skips)
        want_sum = (f"PER-TEST-SUMMARY total=4 pass=2 fail=1 skip=1 self_skip={1 if kind == 'pytest' else 0} "
                    f"verdict=FAIL failing={nm('t3')}")
        got.append((pt == want and r.returncode == 1 and summary(r.stdout) == want_sum, kind, r.returncode,
                    r.stdout))
    check("lines-and-summary", all(g[0] for g in got), got)


def row_cargo_split_line() -> None:
    r = drive("cargo", ["test"], FAKE_KIND="cargo", FAKE_TESTS="a:pass,b:fail", FAKE_SPLIT="1", FAKE_EXIT="101")
    check("cargo-split-line", "PER-TEST a PASS" in r.stdout and "PER-TEST b FAIL" in r.stdout
          and summary(r.stdout).startswith("PER-TEST-SUMMARY total=2 pass=1 fail=1"), r.stdout)


def row_cargo_binary_qualified() -> None:
    tests = ("@bin:target/debug/deps/foo-0123456789abcdef,dup:pass,only_a:pass,"
             "@bin:target/debug/deps/bar-fedcba9876543210.exe,dup:fail")
    r = drive("cargo", ["test"], FAKE_KIND="cargo", FAKE_TESTS=tests, FAKE_EXIT="101")
    pt = [ln for ln in r.stdout.splitlines() if ln.startswith("PER-TEST ")]
    want = ["PER-TEST foo::dup PASS", "PER-TEST foo::only_a PASS", "PER-TEST bar::dup FAIL"]
    check("cargo-binary-qualified", pt == want and r.returncode == 1 and summary(r.stdout) ==
          "PER-TEST-SUMMARY total=3 pass=2 fail=1 skip=0 self_skip=0 verdict=FAIL failing=bar::dup", (pt, r.stdout))
    # a duplicate name that fails in both binaries is listed twice; compare keeps the two distinct
    tests = ("@bin:target/debug/deps/foo-0123456789abcdef,dup:fail,"
             "@bin:target/debug/deps/bar-fedcba9876543210,dup:fail")
    r = drive("cargo", ["test"], FAKE_KIND="cargo", FAKE_TESTS=tests, FAKE_EXIT="101")
    check("cargo-duplicate-both-counted", summary(r.stdout) == "PER-TEST-SUMMARY total=2 pass=0 fail=2 skip=0 self_skip=0 "
          "verdict=FAIL failing=foo::dup,bar::dup", r.stdout)
    d = tmp()
    (d / "head.log").write_text("PER-TEST foo::dup FAIL\nPER-TEST bar::dup FAIL\n", encoding="utf-8")
    (d / "base.log").write_text("PER-TEST foo::dup FAIL\nPER-TEST bar::dup PASS\n", encoding="utf-8")
    r = subprocess.run([PY, str(SCRIPT), "compare", str(d / "head.log"), str(d / "base.log")],
                       env=base_env(), capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("cargo-duplicate-compare-distinct", r.stdout.splitlines() == [
        "PER-TEST-DIFF foo::dup ALSO-FAILS-AT-BASE", "PER-TEST-DIFF bar::dup NEW-FAIL",
        "PER-TEST-DIFF-SUMMARY new=1 also_at_base=1 note=diagnosis-only"], r.stdout)


def row_unparsed_exit_fail() -> None:
    r = drive("cargo", ["test"], FAKE_KIND="cargo", FAKE_TESTS="a:pass,b:pass", FAKE_EXIT="3")
    check("unparsed-exit-fail", r.returncode == 1 and summary(r.stdout) ==
          "PER-TEST-SUMMARY total=2 pass=2 fail=0 skip=0 self_skip=0 verdict=FAIL failing=child-exit:3", r.stdout)
    r = drive("cargo", ["test"], FAKE_KIND="cargo", FAKE_TESTS="a:pass,b:pass", FAKE_EXIT="0")
    check("clean-run-passes", r.returncode == 0 and summary(r.stdout) ==
          "PER-TEST-SUMMARY total=2 pass=2 fail=0 skip=0 self_skip=0 verdict=PASS failing=-", r.stdout)


def row_zero_tests_fail() -> None:
    r = drive("pytest", ["pytest"], FAKE_KIND="pytest", FAKE_TESTS="", FAKE_EXIT="0")
    check("zero-tests-fail", r.returncode == 1 and "total=0 " in summary(r.stdout)
          and "verdict=FAIL" in summary(r.stdout), r.stdout)


def row_compare() -> None:
    d = tmp()
    (d / "head.log").write_text("noise\nPER-TEST a FAIL\nPER-TEST b FAIL\nPER-TEST c PASS\n"
                                "PER-TEST-SUMMARY total=3 pass=1 fail=2 skip=0 self_skip=0 verdict=FAIL failing=a,b\n",
                                encoding="utf-8")
    (d / "base.log").write_text("PER-TEST a PASS\nPER-TEST b FAIL\n", encoding="utf-8")
    r = subprocess.run([PY, str(SCRIPT), "compare", str(d / "head.log"), str(d / "base.log")],
                       env=base_env(), capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("compare-diagnosis-only", r.returncode == 0 and r.stdout.splitlines() == [
        "PER-TEST-DIFF a NEW-FAIL", "PER-TEST-DIFF b ALSO-FAILS-AT-BASE",
        "PER-TEST-DIFF-SUMMARY new=1 also_at_base=1 note=diagnosis-only"], (r.returncode, r.stdout))


def row_module_form() -> None:
    env = base_env(PYTHONPATH=str(SCRIPTS), FAKE_KIND="pytest", FAKE_TESTS="t1:pass")
    r = subprocess.run([PY, "-m", "per_test_run", "run", "--kind", "pytest", "--", PY, FAKE, "pytest"],
                       env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    check("module-form", r.returncode == 0 and summary(r.stdout) ==
          "PER-TEST-SUMMARY total=1 pass=1 fail=0 skip=0 self_skip=0 verdict=PASS failing=-", (r.returncode, r.stdout, r.stderr))


def row_names_and_cluster() -> None:
    sys.path.insert(0, str(SCRIPTS))
    import per_test_run as ptr
    got = []
    pr = ptr.Parser("cargo")
    pr.feed(r"     Running unittests src/lib.rs (C:\My Dir\target\debug\deps\b-0123456789abcdef.exe)")
    got.append((pr.feed("test t1 ... ok") == ("b::t1", "PASS"), pr.binary))
    pr = ptr.Parser("cargo")
    names = []
    for crate in ("a", "b"):
        pr.feed(f"   Doc-tests {crate}")
        names.append(pr.feed("test src/lib.rs - f (line 1) ... ok")[0])
    got.append((names == ["doc-a::src/lib.rs - f (line 1)", "doc-b::src/lib.rs - f (line 1)"], names))
    got.append((ptr._short_cluster_has_x("-Wx") is False and ptr._short_cluster_has_x("-vx") is True, "cluster"))
    check("names-and-cluster", all(g[0] for g in got), got)


def row_self_skip() -> None:
    sys.path.insert(0, str(SCRIPTS))
    import per_test_run as ptr
    got = []
    pr = ptr.Parser("pytest")
    got.append((pr.feed("t/test_a.py::test_gated SKIPPED (needs a capability) [ 50%]") == ("t/test_a.py::test_gated", "SKIP")
                and pr.raw == "SKIPPED", pr.raw))
    got.append((pr.feed("t/test_a.py::test_x XFAIL [100%]") == ("t/test_a.py::test_x", "SKIP") and pr.raw == "XFAIL", pr.raw))
    pr = ptr.Parser("ctest")
    got.append((pr.feed("1/2 Test #1: a ........***Skipped    0.01 sec") == ("a", "SKIP") and pr.raw == "Skipped", pr.raw))
    got.append((pr.feed("2/2 Test #2: b ........***Not Run    0.01 sec") == ("b", "SKIP") and pr.raw == "Not Run", pr.raw))
    pr = ptr.Parser("cargo")
    got.append((pr.feed("test t ... ignored") == ("t", "SKIP") and pr.raw == "ignored", pr.raw))
    check("self-skip-raw-token", all(g[0] for g in got), got)


def row_python_alias_fallback() -> None:
    """A bare python/python3 argv[0] the OS cannot start (dead Windows App Execution Alias, WinError 3) falls back to
    sys.executable; any other unstartable child still refuses (exit 2)."""
    sys.path.insert(0, str(SCRIPTS))
    import per_test_run as ptr
    calls, got = [], []
    real = ptr._popen

    def fake(child, env):
        calls.append(list(child))
        if child[0] in ("python3", "python", "nosuchtool_xyz"):
            raise FileNotFoundError(3, "The system cannot find the path specified")
        return "proc"

    ptr._popen = fake
    try:
        for a0 in ("python3", "python"):
            calls.clear()
            got.append((ptr._spawn([a0, "-m", "pytest"], {}) == "proc"
                        and calls == [[a0, "-m", "pytest"], [sys.executable, "-m", "pytest"]], a0, calls))
        calls.clear()
        try:
            ptr._spawn(["nosuchtool_xyz", "a"], {})
            got.append((False, "nosuchtool raised nothing"))
        except OSError:
            got.append((calls == [["nosuchtool_xyz", "a"]], "nosuchtool", calls))
    finally:
        ptr._popen = real
    r = drive("pytest", [], FAKE_KIND="pytest", FAKE_TESTS="t1:pass")  # sanity: the real path still runs
    cmd = [PY, str(SCRIPT), "run", "--kind", "pytest", "--", "nosuchtool_xyz", "-m", "pytest"]
    r2 = subprocess.run(cmd, env=base_env(), capture_output=True, text=True, encoding="utf-8", timeout=60)
    got.append((r.returncode == 0, "real-run", r.stdout))
    got.append((r2.returncode == 2 and "PER-TEST-REFUSE cannot start child nosuchtool_xyz" in r2.stdout,
                "real-refuse", r2.stdout))
    check("python-alias-fallback", all(g[0] for g in got), got)


def test_per_test() -> None:
    row_cargo_no_fail_fast()
    row_fail_fast_refused()
    row_live_tee()
    row_lines_and_summary()
    row_cargo_split_line()
    row_cargo_binary_qualified()
    row_unparsed_exit_fail()
    row_zero_tests_fail()
    row_compare()
    row_module_form()
    row_names_and_cluster()
    row_self_skip()
    row_python_alias_fallback()


SUITES = {"per-test": test_per_test}


def main() -> None:
    suites = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SUITES)
    for s in suites:
        expect(s in SUITES, f"known suite {s}")
        SUITES[s]()
    print(f"ALL SUITES OK: {' '.join(suites)}")


if __name__ == "__main__":
    main()
