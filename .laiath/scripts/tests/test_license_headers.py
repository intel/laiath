# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""First-party source files carry the Apache-2.0 header (see .claude/rules/behavioral-guidelines.md section 10)."""

from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOL = "tools/add_license_headers.py"
EXCLUDE = "tools/license_header_exclude.txt"
FIX = "python -I tools/add_license_headers.py"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", "-B", TOOL, *args], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8")


def test_no_source_file_lacks_header():
    r = _run("--dry-run", "--list")
    m = re.search(r"^total (\d+)$", r.stdout, re.M)
    assert r.returncode == 0 and m, "tool failed (rc=%s): %s" % (r.returncode, r.stderr[-500:])
    files = [l.split(" ", 1)[1] for l in r.stdout.splitlines() if l.startswith("WOULD-EDIT-FILE ")]
    assert int(m.group(1)) == 0, (
        "%s source file(s) lack the license header (first 50): %s\nFix: %s\n"
        "See .claude/rules/behavioral-guidelines.md section 10."
        % (m.group(1), files[:50], FIX))


def test_exclusion_list_entries_exist_or_are_commented():
    tracked = set(subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
                  .stdout.decode("utf-8").split("\0"))
    bad = []
    for line in (ROOT / EXCLUDE).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ".." in line.split("/") or line.startswith("/") or "\\" in line:
            bad.append("not a repo-relative path: " + line)
        elif line not in tracked:
            bad.append("stale (not in git ls-files), delete this line: " + line)
    assert not bad, "\n".join(bad)


def test_header_text_is_the_standard_one():
    # Files the tool would still edit are covered by the first test; here every tracked source file
    # with our `Copyright (C) 2026 Intel Corporation` line in its first 20 lines must carry the SPDX line.
    ext = {".rs", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hxx", ".py", ".sh", ".js",
           ".sycl", ".cu", ".cuh", ".ps1", ".bat", ".cmd"}
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    bad = []
    for rel in out.decode("utf-8").split("\0"):
        if not rel or Path(rel).suffix not in ext or rel.startswith("embargo/"):
            continue
        p = ROOT / rel
        if not p.is_file() or p.is_symlink():
            continue
        head = "\n".join(p.read_bytes()[:4000].decode("utf-8", "replace").splitlines()[:20])
        # our own header line ends right after "Intel Corporation"; other holders/licences do not match
        if re.search(r"Copyright \(C\) 2026 Intel Corporation\s*$", head, re.M) \
                and "SPDX-License-Identifier: Apache-2.0" not in head:
            bad.append(rel)
    assert not bad, "Intel header without SPDX Apache-2.0 line (first 50): %s" % bad[:50]


def test_tools_dir_is_not_a_license_dir():
    import importlib.util
    spec = importlib.util.spec_from_file_location("add_license_headers", ROOT / "tools" / "add_license_headers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # main() runs only under __main__
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                           capture_output=True).stdout.decode("utf-8").split("\0")
    assert "tools" not in mod.license_dirs([f for f in files if f])
    for name in ("LICENSE", "LICENSE.dompurify", "LICENSE-MPL.dompurify", "NOTICE.txt", "COPYING"):
        assert mod.LIC_NAME.match(name), name
    assert not mod.LIC_NAME.match("license_header_exclude.txt")


def _status() -> str:
    return subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout


def test_help_does_not_edit():
    before = _status()
    r = _run("--help")
    assert r.returncode == 0 and "Usage" in r.stdout, (r.returncode, r.stdout[-300:], r.stderr[-300:])
    assert _status() == before


def test_unknown_option_rejected():
    before = _status()
    r = _run("--no-such-flag")
    assert r.returncode == 2, (r.returncode, r.stdout[-300:], r.stderr[-300:])
    assert _status() == before


def test_check_exit_code_matches_total():
    r = _run("--check")
    m = re.search(r"^total (\d+)$", r.stdout, re.M)
    assert m, "no total line (rc=%s): %s" % (r.returncode, r.stderr[-500:])
    assert r.returncode == (1 if int(m.group(1)) > 0 else 0), (r.returncode, m.group(1))


class LicenseHeaders(unittest.TestCase):
    """unittest entry points so `python -I -m unittest discover` collects the checks."""

    def test_help_does_not_edit(self):
        test_help_does_not_edit()

    def test_unknown_option_rejected(self):
        test_unknown_option_rejected()

    def test_check_exit_code_matches_total(self):
        test_check_exit_code_matches_total()

    def test_tools_dir_is_not_a_license_dir(self):
        test_tools_dir_is_not_a_license_dir()

    def test_no_source_file_lacks_header(self):
        test_no_source_file_lacks_header()

    def test_exclusion_list_entries_exist_or_are_commented(self):
        test_exclusion_list_entries_exist_or_are_commented()

    def test_header_text_is_the_standard_one(self):
        test_header_text_is_the_standard_one()


if __name__ == "__main__":
    unittest.main()
