#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Post-Test-Marker Reminder — PostToolUse Hook for Write/Edit

When a test file under `workloads/tests_e2e/` (pytest) or
`laiath/crates/**.rs` (Rust) is written/edited, scan the file for
test sites (`def test_*`, `#[test]`, `#[tokio::test]`) that are
MISSING the marker block defined in `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md`.
If any are found, inject a reminder to run `/laiath:wl-test-add-marker`
(`.claude/commands/laiath/wl-test-add-marker.md`).

Hook input  (stdin JSON): { "tool_name": "Write"|"Edit"|"MultiEdit",
                            "tool_input": { "file_path": "..." },
                            "tool_output": "..." }
Hook output (stdout JSON): { "hookSpecificOutput": {
                                 "hookEventName": "PostToolUse",
                                 "additionalContext": "..." } }
                           or prints nothing when there is nothing to say (always exits 0).

Decision tree (`main()`); any "no" below prints nothing (a printed object is stored
as a transcript attachment on every call):
  stdin is JSON?                                   (else nothing)
  tool_name in Write / Edit / MultiEdit?
  `is_target_file(file_path)` is "pytest" or "rust"?
      pytest: path under `workloads/tests_e2e/`, ends `.py`, basename
              contains `test_`
      rust:   path under `laiath/crates/`, ends `.rs`
      (relative paths and Windows separators are handled)
  does THIS edit's ADDED text introduce a new test site?
      added text = `content` (Write), `new_string` (Edit), or all
      `new_string`s concatenated (MultiEdit). Editing a file without adding
      a `def test_*` / `#[test]` / `#[tokio::test]` line never fires.
  can the file be read from disk?
  does the scan find offenders in the whole file?
  -> emit the reminder (first 5 offenders sampled, rest counted); it names the legal `feature=` values
     (`legal_features()`: the Feature axis line of `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md`, the one owner of that list).

Offender scan (false positives are tolerated; the message is a reminder,
not a block):
  Pytest: a `def test_*` is flagged unless `pytest.mark.model(` appears in
    the 10 lines before it, or the file contains both a `pytestmark =`
    assignment and a `pytest.mark.model(` call anywhere (approximation of a
    module-level model marker).
  Rust: a `#[test]` / `#[tokio::test]` attribute line is flagged unless
    `#[laiath_test(` appears in the 25 lines before it. Macro self-tests
    that legitimately need no marker will be flagged.

The validators (`laiath/crates/laiath-test-macros`, `workloads/tests_e2e/conftest.py`)
are the authoritative gate; this hook is best-effort.
"""

import json
import os
import re
import sys

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PYTEST_DEF = re.compile(r"^\s*def\s+(test_[A-Za-z0-9_]+)\s*\(")
RUST_TEST_ATTR = re.compile(r"^\s*#\[(test|tokio::test)\]\s*$")
RUST_LAIATH_TEST = re.compile(r"#\[laiath_test\s*\(")
PYTEST_MODEL_MARK = re.compile(r"pytest\.mark\.model\s*\(")
PYTEST_PYTESTMARK = re.compile(r"^\s*pytestmark\s*=", re.MULTILINE)


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FEATURE_AXIS = re.compile(r"\*\*Feature axis\*\*[^(]*\(([^)]*)\)")


def legal_features(root: str = REPO_ROOT) -> str:
    """Legal `feature=` values as `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` lists them on its Feature axis line (the one owner
    of that fact); '' when the spec or the line is absent."""
    try:
        with open(os.path.join(root, "laiath", "crates", "laiath-test-macros", "docs", "marker-vocabulary-spec.md"), "r", encoding="utf-8") as f:
            m = FEATURE_AXIS.search(f.read())
    except OSError:
        return ""
    return m.group(1).strip() if m else ""


def is_target_file(path: str) -> str:
    """Return 'pytest', 'rust', or '' (skip).

    Robust to relative paths (no leading slash) and Windows separators.
    Production traces use absolute paths, but the regex form ensures
    the hook scans rather than silently approves on edge inputs.
    """
    p = path.replace("\\", "/")
    if (
        re.search(r"(^|/)workloads/tests_e2e/", p)
        and p.endswith(".py")
        and "test_" in os.path.basename(p)
    ):
        return "pytest"
    if re.search(r"(^|/)laiath/crates/", p) and p.endswith(".rs"):
        return "rust"
    return ""


def find_pytest_offenders(text: str) -> list:
    """List of (lineno, fn_name) for pytest tests missing model marker."""
    lines = text.splitlines()
    # Module-level pytestmark with model(): if the entire pytestmark block
    # contains pytest.mark.model(, every test inherits it (closest-marker-
    # wins per pytest MRO; per-test override is also OK). We approximate by
    # checking the whole file for `pytestmark` AND `pytest.mark.model(`.
    has_module_model = (
        PYTEST_PYTESTMARK.search(text) is not None
        and PYTEST_MODEL_MARK.search(text) is not None
    )
    offenders = []
    for i, line in enumerate(lines):
        m = PYTEST_DEF.match(line)
        if not m:
            continue
        fn = m.group(1)
        # Look back up to 10 lines for a per-test @pytest.mark.model(
        start = max(0, i - 10)
        nearby = "\n".join(lines[start:i])
        has_per_test_model = PYTEST_MODEL_MARK.search(nearby) is not None
        if not has_per_test_model and not has_module_model:
            offenders.append((i + 1, fn))
    return offenders


def find_rust_offenders(text: str) -> list:
    """List of (lineno, kind) for Rust #[test]/#[tokio::test] missing
    a #[laiath_test(...)] within the preceding 25 lines.

    Note: false positives are tolerated by design — macro self-tests
    (e.g., `registry_populated` in laiath-test-macros/tests/smoke.rs)
    legitimately don't need #[laiath_test] but will be flagged here.
    The reminder is informational, not a block; the user judges per
    site whether to invoke `/laiath:wl-test-add-marker` or ignore.
    """
    lines = text.splitlines()
    offenders = []
    for i, line in enumerate(lines):
        m = RUST_TEST_ATTR.match(line)
        if not m:
            continue
        start = max(0, i - 25)
        window = "\n".join(lines[start:i])
        if RUST_LAIATH_TEST.search(window):
            continue  # already marked
        offenders.append((i + 1, m.group(1)))
    return offenders


def get_added_text(data: dict) -> str:
    """Text this specific edit is ADDING, per tool_name.

    Edit: `new_string`. Write: `content` (a Write replaces the whole
    file, so its entire content counts as added). MultiEdit: the
    concatenation of each block's `new_string`. Used to gate the
    reminder to edits that add a NEW test site, not edits that merely
    touch a file with pre-existing (untouched) tests (plan.md F5).
    """
    tool_name = data.get("tool_name", "")
    tool_input = data.get("tool_input", {}) or {}
    if tool_name == "Write":
        return tool_input.get("content", "") or ""
    if tool_name == "Edit":
        return tool_input.get("new_string", "") or ""
    if tool_name == "MultiEdit":
        edits = tool_input.get("edits", []) or []
        return "\n".join((e.get("new_string", "") or "") for e in edits)
    return ""


def added_test_site(added_text: str, kind: str) -> bool:
    """True if the ADDED text itself introduces a new test-site pattern
    (a `def test_*` for pytest, a `#[test]`/`#[tokio::test]` for Rust).
    """
    pattern = PYTEST_DEF if kind == "pytest" else RUST_TEST_ATTR
    return any(pattern.match(line) for line in added_text.splitlines())


def main():
    try:
        data = json.loads((sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()))
    except Exception:
        return

    tool_name = data.get("tool_name", "")
    if tool_name not in ("Write", "Edit", "MultiEdit"):
        return

    file_path = data.get("tool_input", {}).get("file_path", "")
    kind = is_target_file(file_path)
    if not kind:
        return

    if not added_test_site(get_added_text(data), kind):
        return

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except Exception:
        return

    if kind == "pytest":
        offenders = find_pytest_offenders(text)
    else:  # rust
        offenders = find_rust_offenders(text)

    if not offenders:
        return

    sample = ", ".join(
        f"{fn}@L{ln}" for ln, fn in offenders[:5]
    )
    more = f" (+{len(offenders) - 5} more)" if len(offenders) > 5 else ""

    if kind == "pytest":
        scope = (
            f"{len(offenders)} pytest test(s) without `@pytest.mark.model(...)` "
            f"(per-test or module-level): {sample}{more}"
        )
    else:
        scope = (
            f"{len(offenders)} Rust test(s) without `#[laiath_test(...)]` "
            f"in the preceding 25 lines: {sample}{more}"
        )

    msg = (
        "New test sites lack markers: {path} ({scope}). "
        "{features} "
        "NEXT: run /laiath:wl-test-add-marker on them before commit."
    ).format(scope=scope, path=os.path.basename(file_path), features=(
        f"Legal feature= values: {legal_features()}"
        if legal_features() else "Legal feature= values: see laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md, Feature axis."))

    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": msg,
        }
    }))


if __name__ == "__main__":
    main()
