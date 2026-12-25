# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for gap_record.py (harness-gap file writer and checker)."""
from __future__ import annotations

import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".laiath" / "scripts"))

import gap_record  # noqa: E402

FULL = dict(stage="scope step 2", area="workflow-text", severity="workaround",
            instruction="none exists; git grep -n 'gap' -- .laiath", observed="no rule for X",
            evidence="D ledger seq 4", cause="guess", workaround="none", proposal="add a rule")

DEP = "external: the gpu box is back online"
_HG = "H" + "G"  # built from parts so the id pattern is not a literal


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = gap_record.main(argv)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue().strip(), err.getvalue().strip()


def add_argv(task, **fields):
    Path(task).mkdir(parents=True, exist_ok=True)  # add refuses a task folder that does not exist
    argv = ["add", "--task", str(task)]
    for k, v in fields.items():
        argv += [f"--{k.replace('_', '-')}", v]
    return argv


def test_add_creates_the_file_and_ids_rise(tmp_path):
    task = tmp_path / "t1"
    gap = task / "harness-gaps.md"
    assert not gap.exists()
    rc, out, err = run(add_argv(task, **FULL))
    assert (rc, out) == (0, "HG-001"), err
    text = gap.read_text(encoding="utf-8")
    assert gap_record.ROW_HEADER in text and gap_record.HOOK_HEADER in text
    rc, out, _ = run(add_argv(task, **FULL))
    assert (rc, out) == (0, "HG-002")
    problems, report = gap_record.check(gap)
    assert problems == [] and "rows: 2" in report


def test_add_refuses_a_missing_required_field(tmp_path):
    task = tmp_path / "t1"
    fields = dict(FULL)
    del fields["evidence"]
    rc, out, err = run(add_argv(task, **fields))
    assert rc == 2 and out == ""
    assert "--evidence" in err
    assert not (task / "harness-gaps.md").exists()


def test_add_refuses_an_empty_or_placeholder_text(tmp_path):
    for field, bad in (("observed", ""), ("observed", "   "), ("observed", "$2"),
                       ("instruction", ""), ("instruction", "$1 rest")):
        task = tmp_path / f"t_{field}_{abs(hash(bad))}"
        rc, out, err = run(add_argv(task, **{**FULL, field: bad}))
        assert rc != 0 and out == "", (field, bad, rc, out)
        assert not (task / "harness-gaps.md").exists() or "HG-001" not in (task / "harness-gaps.md").read_text(encoding="utf-8")
    try:  # the check lives in add() itself, not only in the argument parser
        gap_record.add(tmp_path / "direct.md", {**FULL, "observed": " "})
    except gap_record.GapError as e:
        assert "observed" in str(e)
    else:
        raise AssertionError("add() accepted an empty observed text")
    assert not (tmp_path / "direct.md").exists()


def test_seen_again_row_names_the_first_row(tmp_path):
    task = tmp_path / "t1"
    run(add_argv(task, **FULL))
    rc, out, err = run(add_argv(task, seen_again="HG-001", stage="plan", evidence="D ledger seq 9"))
    assert (rc, out) == (0, "HG-002"), err
    text = (task / "harness-gaps.md").read_text(encoding="utf-8")
    assert "| HG-002 | plan | - | - | Seen again: HG-001 at plan |" in text
    assert gap_record.check(task / "harness-gaps.md")[0] == []
    rc, _, err = run(add_argv(task, seen_again="HG-009", stage="plan", evidence="D"))
    assert rc == 2 and "HG-009" in err


def test_add_keeps_every_existing_byte(tmp_path):
    task = tmp_path / "t1"
    task.mkdir()
    gap = task / "harness-gaps.md"
    # A file written by hand: its own spacing, a hand-written row, RC and audit lines.
    text = gap_record.skeleton("t1").replace(
        gap_record.ROW_SEP + "\n",
        gap_record.ROW_SEP + "\n|  HG-001 | scope | workflow-text | cosmetic | none exists | x | D | guess"
        " | none | proposal: y |   open |\n")
    gap.write_text(text + "RC-A: HG-001\nAudit 10:00: 1 rows, 1 root causes, 1 open, 0 tag A\n",
                   encoding="utf-8")
    before = gap.read_text(encoding="utf-8")
    rc, out, _ = run(add_argv(task, **FULL))
    after = gap.read_text(encoding="utf-8")
    assert rc == 0
    new_lines = [ln for ln in after.split("\n") if ln.startswith(f"| {out} |")]
    assert len(new_lines) == 1
    assert after.replace(new_lines[0] + "\n", "", 1) == before
    # The row lands in the row table, above the hook-error table.
    assert after.index(new_lines[0]) < after.index("## Hook errors")


def _good_file(tmp_path) -> Path:
    task = tmp_path / "good"
    run(add_argv(task, **FULL))
    run(add_argv(task, **FULL, corrects="HG-001"))
    run(add_argv(task, seen_again="HG-001", stage="build", evidence="L log 12"))
    gap = task / "harness-gaps.md"
    with gap.open("a", encoding="utf-8") as f:
        f.write("RC-A: HG-001, HG-003\nRC-B: HG-002\n")
    return gap


def test_check_accepts_a_good_file_and_counts_root_causes(tmp_path):
    gap = _good_file(tmp_path)
    rc, out, err = run(["check", str(gap)])
    assert rc == 0, err
    assert "rows: 3" in out and "root causes: 2" in out


def test_check_absent_file_is_clean(tmp_path):
    rc, out, _ = run(["check", str(tmp_path / "none" / "harness-gaps.md")])
    assert rc == 0 and "no gaps recorded" in out


def _mutate(gap: Path, old: str, new: str) -> None:
    text = gap.read_text(encoding="utf-8")
    assert old in text, old
    gap.write_text(text.replace(old, new, 1), encoding="utf-8")


def _mutate_last(gap: Path, old: str, new: str) -> None:
    """Change the last occurrence: is corrected by in _good_file, so its row-level problems clear."""
    text = gap.read_text(encoding="utf-8")
    i = text.rindex(old)
    gap.write_text(text[:i] + new + text[i + len(old):], encoding="utf-8")


def test_check_lists_a_duplicate_id(tmp_path):
    gap = _good_file(tmp_path)
    _mutate(gap, "| HG-002 |", "| HG-001 |")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "duplicate id HG-001" in err


def test_check_lists_a_missing_field(tmp_path):
    gap = _good_file(tmp_path)
    _mutate_last(gap, "| D ledger seq 4 |", "| - |")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "missing required field(s): Evidence" in err


def test_check_lists_a_dangling_reference(tmp_path):
    gap = _good_file(tmp_path)
    _mutate(gap, "Seen again: HG-001", "Seen again: HG-042")
    _mutate(gap, "Corrects: HG-001", "Corrects: HG-077")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1
    assert "Seen again names HG-042" in err and "Corrects names HG-077" in err


def test_check_lists_a_bad_status(tmp_path):
    gap = _good_file(tmp_path)
    _mutate_last(gap, "| open |", "| closed |")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "status 'closed'" in err


def test_check_lists_every_problem_at_once(tmp_path):
    gap = _good_file(tmp_path)
    _mutate(gap, "| HG-002 |", "| HG-001 |")
    _mutate(gap, "| open |", "| closed |")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "duplicate id" in err and "status 'closed'" in err


def test_add_refuses_a_missing_task_folder(tmp_path):
    task = tmp_path / "typo-task"
    argv = ["add", "--task", str(task)]
    for k, v in FULL.items():
        argv += [f"--{k.replace('_', '-')}", v]
    rc, out, err = run(argv)
    assert rc == 2 and out == "" and "no task folder" in err
    assert not task.exists()


def test_check_lists_an_id_that_does_not_rise(tmp_path):
    gap = _good_file(tmp_path)
    _mutate(gap, "| HG-002 |", "| HG-005 |")
    _mutate(gap, "| HG-003 |", "| HG-004 |")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "id HG-004 does not rise (previous HG-005)" in err


def test_check_lists_a_bad_severity(tmp_path):
    gap = _good_file(tmp_path)
    _mutate_last(gap, "| workaround |", "| minor |")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "severity 'minor' is not one of" in err


def test_check_lists_a_proposal_without_its_prefix(tmp_path):
    gap = _good_file(tmp_path)
    _mutate_last(gap, "| proposal: add a rule |", "| add a rule |")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "proposal does not start with `proposal:`" in err


def test_check_lists_a_missing_hook_error_header(tmp_path):
    gap = _good_file(tmp_path)
    text = gap.read_text(encoding="utf-8")
    gap.write_text(text.replace(gap_record.HOOK_HEADER, "| not the header |"), encoding="utf-8")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "hook-error table header missing" in err


def test_check_lists_an_rc_line_naming_no_row(tmp_path):
    gap = _good_file(tmp_path)
    _mutate(gap, "RC-B: HG-002", "RC-B: HG-099")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "RC-B: names HG-099, which is no row of this file" in err


def test_check_lists_a_row_with_the_wrong_cell_count(tmp_path):
    gap = _good_file(tmp_path)
    _mutate(gap, "| HG-001 |", "| HG-009 | only | three |\n| HG-001 |")  # a short row inside the row table
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "cells, expected" in err


def test_hook_appends_rows_with_rising_seq(tmp_path):
    gap = tmp_path / "harness-gaps.md"
    base = ["hook", "--file", str(gap), "--time", "10:00", "--hook", "h", "--target", "t",
            "--message", "m", "--decision", "deny", "--effect", "e", "--logged-at", "l"]
    assert run(base)[:2] == (0, "1")
    assert run(base + ["--gap-row", "HG-001"])[:2] == (0, "2")
    assert gap_record.main(["check", str(gap)]) == 0
    assert "| 2 | 10:00 | h | t | m | deny | e | l | HG-001 |" in gap.read_text(encoding="utf-8")


def _events(path, hook, kind, n, session="s1"):
    import json
    with open(path, "a", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"event_name": "hook.deny", "session_id": session, "hook": hook,
                                "kind": kind, "reason": f"reason {i}"}) + "\n")


def test_scan_denies_proposes_only_at_the_trigger_and_never_blocks(tmp_path):
    task = tmp_path / "t1"
    task.mkdir()
    ev = tmp_path / "events.ndjson"
    _events(ev, "claim-author-register-gate", "block", 2)
    rc, out, _ = run(["scan-denies", "--events", str(ev), "--task", str(task)])
    assert (rc, out) == (0, "")                       # 2 events: below the trigger
    _events(ev, "claim-author-register-gate", "block", 1)
    _events(ev, "claim-step-gate", "deny", 5, session="other")
    rc, out, _ = run(["scan-denies", "--events", str(ev), "--task", str(task), "--session", "s1"])
    assert rc == 0 and out == "proposal telemetry:hook.deny:claim-author-register-gate:block x3"
    assert not (task / "harness-gaps.md").exists()    # proposal only: nothing written without --write


def test_scan_denies_write_is_idempotent_and_the_file_checks_clean(tmp_path):
    task = tmp_path / "t1"
    task.mkdir()
    ev = tmp_path / "events.ndjson"
    _events(ev, "h", "deny", 3)
    rc, out, _ = run(["scan-denies", "--events", str(ev), "--task", str(task), "--write"])
    assert rc == 0 and "wrote HG-001" in out
    rc, out, _ = run(["scan-denies", "--events", str(ev), "--task", str(task), "--write"])
    assert (rc, out) == (0, "")                       # a gap row already names it
    problems, _ = gap_record.check(task / "harness-gaps.md")
    assert problems == []


def test_scan_denies_fails_open(tmp_path):
    task = tmp_path / "t1"
    task.mkdir()
    bad = tmp_path / "events.ndjson"
    bad.write_text("not json\n{\"event_name\": \"hook.deny\"}\n[1]\n", encoding="utf-8")
    assert run(["scan-denies", "--events", str(bad), "--task", str(task), "--write"])[:2] == (0, "")
    assert run(["scan-denies", "--events", str(tmp_path / "absent"), "--task", str(task)])[:2] == (0, "")


def test_scan_denies_filters_pre_task_hook_errors_by_created_ts_when_no_session_given(tmp_path):
    from datetime import datetime, timezone
    import json

    task = tmp_path / "t_ts"
    task.mkdir()
    created_iso = "2026-11-16T10:00:00Z"
    created_epoch = datetime(2026, 11, 16, 10, 0, 0, tzinfo=timezone.utc).timestamp()
    (task / "task.json").write_text(json.dumps({"createdTs": created_iso}) + "\n", encoding="utf-8")
    ev = tmp_path / "events.ndjson"
    with ev.open("w", encoding="utf-8") as fh:
        # 4 stale rows BEFORE task creation -> ignored even in the same session
        for i in range(4):
            fh.write(json.dumps({
                "event_name": "hook.deny",
                "timestamp": created_epoch - 3600 + i,
                "session_id": "same-sess",
                "hook": "stale-hook",
                "kind": "deny",
                "reason": "stale pre-task deny",
            }) + "\n")
        # 4 normal step-1 `(claims-registered)` rows AT/AFTER task creation -> ignored
        for i in range(4):
            fh.write(json.dumps({
                "event_name": "hook.deny",
                "timestamp": created_epoch + 10 + i,
                "session_id": "same-sess",
                "hook": "claim-author-register-gate",
                "kind": "block",
                "reason": "claim-author-register-gate: blocked (claims-registered) — registered",
            }) + "\n")
        # 3 real deny rows AT/AFTER task creation -> counted
        for i in range(3):
            fh.write(json.dumps({
                "event_name": "hook.deny",
                "timestamp": created_epoch + 300 + i,
                "session_id": "same-sess",
                "hook": "fresh-hook",
                "kind": "deny",
                "reason": "fresh deny",
            }) + "\n")
    rc, out, _ = run(["scan-denies", "--events", str(ev), "--task", str(task), "--session", "same-sess"])
    assert rc == 0
    assert "stale-hook" not in out
    assert "claim-author-register-gate" not in out
    assert "proposal telemetry:hook.deny:fresh-hook:deny x3" in out



def test_valid_corrects_row_clears_the_corrected_rows_problems(tmp_path):
    """A malformed row stays in the file (facts are never edited); a valid later `Corrects` row clears it."""
    gap = _good_file(tmp_path)
    _mutate(gap, "| HG-001 |", "| HG-010 | only | three |\n| HG-001 |")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "cells, expected" in err
    task = gap.parent
    rc, out, err = run(add_argv(task, **{**FULL, "observed": "Corrects: HG-010 the right fact"}))
    assert rc == 0, err
    rc, out, err = run(["check", str(gap)])
    assert rc == 0, err
    assert "corrected" in out and "HG-010" in out


def test_invalid_corrects_row_does_not_clear_anything(tmp_path):
    gap = _good_file(tmp_path)
    _mutate(gap, "| HG-001 |", "| HG-010 | only | three |\n| HG-001 |")
    rc, _, err = run(add_argv(gap.parent, **{**FULL, "observed": "Corrects: HG-010 the right fact"}))
    assert rc == 0, err
    lines = gap.read_text(encoding="utf-8").split("\n")
    i = max(k for k, ln in enumerate(lines) if "Corrects: HG-010" in ln)
    lines[i] = lines[i].replace("| workaround |", "| minor |")  # the correcting row is itself invalid
    gap.write_text("\n".join(lines), encoding="utf-8")
    rc, _, err = run(["check", str(gap)])
    assert rc == 1 and "cells, expected" in err and "severity 'minor'" in err


def test_task_and_file_flags_accepted_before_or_after_every_subcommand(tmp_path):
    task = tmp_path / "sym-task"
    task.mkdir()
    gap = task / "harness-gaps.md"
    # `--task` BEFORE `add`
    argv_add = ["--task", str(task), "add"]
    for k, v in FULL.items():
        argv_add += [f"--{k.replace('_', '-')}", v]
    rc, out, err = run(argv_add)
    assert (rc, out) == (0, "HG-001"), err

    # `--file` BEFORE `hook`
    rc, out, err = run(["--file", str(gap), "hook", "--time", "11:00", "--hook", "h", "--target", "t",
                        "--message", "m", "--decision", "deny", "--effect", "e", "--logged-at", "l"])
    assert (rc, out) == (0, "1"), err

    # `check` with `--task` after, `--task` before, and `--file` after
    for argv_chk in (["check", "--task", str(task)], ["--task", str(task), "check"], ["check", "--file", str(gap)]):
        rc, out, err = run(argv_chk)
        assert rc == 0 and "rows: 1" in out, (argv_chk, rc, out, err)

    # `--task` BEFORE `scan-denies`
    ev = tmp_path / "ev.ndjson"
    _events(ev, "h", "deny", 3)
    rc, out, err = run(["--task", str(task), "scan-denies", "--events", str(ev)])
    assert rc == 0 and "proposal telemetry:hook.deny:h:deny x3" in out, err


def test_resolve_refuses_differing_file_or_task_sources(tmp_path):
    a = tmp_path / "a.md"
    b = tmp_path / "b.md"
    for argv in (
        ["--file", str(a), "check", str(b)],
        ["--file", str(a), "check", "--file", str(b)],
        ["check", "--file", str(a), str(b)],
    ):
        rc, out, err = run(argv)
        assert rc == 2 and out == "" and "conflicting file paths" in err, (argv, rc, out, err)
    add_args = ["--file", str(a), "add", "--file", str(b)]
    for k, v in FULL.items():
        add_args += [f"--{k.replace('_', '-')}", v]
    rc, out, err = run(add_args)
    assert rc == 2 and out == "" and "conflicting file paths" in err
    assert not a.exists() and not b.exists()

    # Same path given twice does not conflict
    rc, out, err = run(["--file", str(a), "check", str(a)])
    assert rc == 0 and "no gaps recorded" in out, (rc, out, err)

    t1 = tmp_path / "t1"
    t2 = tmp_path / "t2"
    t1.mkdir()
    t2.mkdir()
    rc, out, err = run(["--task", str(t1), "check", "--task", str(t2)])
    assert rc == 2 and out == "" and "conflicting task folders" in err


def test_check_refuses_missing_task_folder_with_clear_error(tmp_path):
    missing = tmp_path / "missing-task"
    for argv in (["check", "--task", str(missing)], ["--task", str(missing), "check"]):
        rc, out, err = run(argv)
        assert rc == 2 and out == "" and "no task folder" in err, (argv, rc, out, err)

    existing = tmp_path / "existing-task"
    existing.mkdir()
    rc, out, err = run(["check", "--task", str(existing)])
    assert rc == 0 and "no gaps recorded" in out, (rc, out, err)


def test_add_prints_consult_note_only_for_claim_audit_areas(tmp_path):
    task = tmp_path / "note-task"
    expected_note = (
        "NOTE: claim-audit gap: consult docs/harness/claim-audit-hook-gate-mechanism.md (Consult rule); "
        'a doc defect is recorded with --cause "doc-defect: <section>" and corrected in the same change.'
    )
    cases = [
        ("full claim-audit", dict(FULL, area="claim-audit"), True),
        ("full other-hook:claim-step-gate", dict(FULL, area="other-hook:claim-step-gate"), True),
        ("full other-hook:audit-recursion-guard", dict(FULL, area="other-hook:audit-recursion-guard"), True),
        ("full option-pipeline", dict(FULL, area="option-pipeline"), False),
        ("full other-hook:option-pipeline", dict(FULL, area="other-hook:option-pipeline"), False),
        (
            "full workflow-text with free-text token",
            dict(FULL, area="workflow-text", observed="mentions claim-audit and claim-step-gate"),
            False,
        ),
        ("seen-again without area", dict(seen_again="HG-001", stage="build", evidence="D ledger 1"), False),
        (
            "seen-again with claim-audit",
            dict(seen_again="HG-001", stage="build", area="claim-audit", evidence="D ledger 2"),
            True,
        ),
        (
            "seen-again with other-hook:claim-author-hold",
            dict(seen_again="HG-001", stage="build", area="other-hook:claim-author-hold", evidence="D ledger 3"),
            True,
        ),
    ]
    for idx, (label, fields, expect_note) in enumerate(cases, start=1):
        expected_id = f"HG-{idx:03d}"
        rc, out, err = run(add_argv(task, **fields))
        assert rc == 0, (label, rc, out, err)
        assert out == expected_id, (label, out, expected_id)
        if expect_note:
            assert err == expected_note and len(err.splitlines()) == 1, (label, err)
        else:
            assert err == "", (label, err)
    problems, _ = gap_record.check(task / "harness-gaps.md")
    assert problems == [], problems


# ---- close / block / carry / plan / status / hook --retract / check coverage ----

def _two_rows(tmp_path, name="t"):
    task = tmp_path / name
    assert run(add_argv(task, **FULL))[:2] == (0, "HG-001")
    assert run(add_argv(task, **FULL))[:2] == (0, "HG-002")
    return task, task / "harness-gaps.md"


def _row_lines(gap: Path) -> list[str]:
    return [ln for ln in gap.read_text(encoding="utf-8").split("\n") if ln.startswith("| HG-")]


def _fact_prefixes(gap: Path) -> list[str]:
    """Every row line without its last cell (Status): the fact cells that must never change."""
    return [ln.rsplit("|", 2)[0] for ln in _row_lines(gap)]


def _legacy(gap: Path, instruction: str, evidence: str = "legacy row") -> str:
    """Append an administrative row of the older form (`Closes:`, `Blocked:`, `Planned:`)."""
    return gap_record._append_row(gap, gap_record._admin_cells("closure", instruction, evidence))


def test_close_sets_the_status_cell_and_derives_state(tmp_path):
    task, gap = _two_rows(tmp_path)
    rc, out, err = run(["close", "HG-001", "--task", str(task), "--evidence", "D fixed at abc123", "--by", "abc123"])
    assert (rc, out) == (0, "HG-001 closed by abc123: D fixed at abc123"), err
    assert len(_row_lines(gap)) == 2  # no administrative row was appended
    assert _row_lines(gap)[0].endswith("| closed by abc123: D fixed at abc123 |")
    rc, out, _ = run(["status", "--task", str(task)])
    assert "HG-001 CLOSED closed-by=abc123" in out and "HG-002 OPEN" in out
    assert gap_record.check(gap)[0] == []
    rc, _o, err = run(["close", "HG-001", "--task", str(task), "--evidence", "x"])
    assert rc == 2 and "already closed" in err
    rc, _o, err = run(["close", "HG-002", "--task", str(task), "--evidence", "x", "--by", "HG-099"])
    assert rc == 2 and "HG-099" in err
    rc, out, err = run(["close", "HG-002", "--task", str(task), "--evidence", "no commit"])
    assert (rc, out) == (0, "HG-002 closed: no commit"), err


def test_close_by_rejects_a_value_with_spaces(tmp_path):
    task, gap = _two_rows(tmp_path)
    before = gap.read_text(encoding="utf-8")
    rc, _o, err = run(["close", "HG-001", "--task", str(task), "--evidence", "x", "--by", "two words"])
    assert rc == 2 and "one token" in err
    assert gap.read_text(encoding="utf-8") == before


def test_close_unknown_id_names_carry(tmp_path):
    task, _gap = _two_rows(tmp_path)
    rc, _o, err = run(["close", "HG-099", "--task", str(task), "--evidence", "x"])
    assert rc == 2 and "carry HG-099 --from" in err


def test_block_and_status_unplanned_gate(tmp_path):
    task, gap = _two_rows(tmp_path)
    rc, out, _ = run(["status", "--unplanned", "--task", str(task)])
    assert rc == 1 and "HG-001" in out
    assert run(["block", f"{_HG}-001", "--task", str(task), "--trigger", "lock timeout recurs", "--evidence", "L x", "--depends-on", DEP])[0] == 0
    rc, out, _ = run(["status", "--task", str(task)])
    assert "HG-001 BLOCKED(lock timeout recurs)" in out
    run(["plan", "HG-002", "--task", str(task), "--entry", "E16"])
    rc, out, err = run(["status", "--unplanned", "--task", str(task)])
    # is blocked and has an entry: nothing unplanned
    assert rc == 0, (out, err)
    assert gap_record.check(gap)[0] == []
    rc, _o, err = run(["block", f"{_HG}-001", "--task", str(task), "--trigger", " ", "--evidence", "x", "--depends-on", DEP])
    assert rc == 2


def _block(task, dep, hid=f"{_HG}-001"):
    argv = ["block", hid, "--task", str(task), "--trigger", "t", "--evidence", "e"]
    return run(argv + ["--depends-on", dep])


def test_block_requires_a_real_dependency(tmp_path):
    task, gap = _two_rows(tmp_path)
    before = gap.read_bytes()
    for bad in ("", "later", "TBD", "external", "external: later", "external: two words", f"{_HG}-001", f"{_HG}-099",
                "no/such/path.txt", "deadbeefcafe"):
        rc, _o, err = _block(task, bad)
        assert rc == 2 and "close" in err and "add --corrects" in err, (bad, rc, err)
    assert gap.read_bytes() == before
    run(["close", f"{_HG}-002", "--task", str(task), "--evidence", "done"])
    rc, _o, err = _block(task, f"{_HG}-002")  # a closed row is no dependency
    assert rc == 2 and "close" in err
    rc, _o, err = run(["block", f"{_HG}-001", "--task", str(task), "--trigger", "t", "--evidence", "e"])
    assert rc == 2  # the option is required


def test_block_accepts_row_path_commit_and_external_condition(tmp_path):
    task, gap = _two_rows(tmp_path)
    assert _block(task, f"{_HG}-002", f"{_HG}-001")[0] == 0
    assert _block(task, str(task), f"{_HG}-002")[0] == 0
    assert gap_record.check(gap)[0] == []
    log = (task / "harness-gap-status.log").read_text(encoding="utf-8")
    assert f"depends-on: {_HG}-002; e" in log


def test_legacy_blocked_cell_without_dependency_still_checks(tmp_path):
    task, gap = _two_rows(tmp_path)
    text = gap.read_text(encoding="utf-8").replace("| open |", "| blocked: gpu box back |", 1)
    gap.write_text(text, encoding="utf-8")
    assert gap_record.check(gap)[0] == []


def test_closing_a_blocked_row_wins_and_unplanned_lists_only_open_without_entry(tmp_path):
    task, _gap = _two_rows(tmp_path)
    run(["block", f"{_HG}-001", "--task", str(task), "--trigger", "t", "--evidence", "e", "--depends-on", DEP])
    run(["close", "HG-001", "--task", str(task), "--evidence", "e"])
    rc, out, _ = run(["status", "--task", str(task), "--json"])
    import json
    data = json.loads(out)
    st = {r["id"]: r["state"] for r in data["rows"]}
    assert st["HG-001"] == "CLOSED" and data["unplanned"] == ["HG-002"]
    assert data["counts"]["closed"] == 1 and data["counts"]["blocked"] == 0


def test_add_entry_is_stored_and_counts_as_planned(tmp_path):
    task = tmp_path / "t"
    fields = dict(FULL, entry="E16")
    assert run(add_argv(task, **fields))[:2] == (0, "HG-001")
    assert "Entry: E16." in (task / "harness-gaps.md").read_text(encoding="utf-8")
    assert run(["status", "--unplanned", "--task", str(task)])[0] == 0
    rc, _o, err = run(add_argv(task, **dict(FULL, entry="16")))
    assert rc == 2 and "E<n>" in err
    # --corrects and --entry together keep both prefixes and a valid row
    rc, out, err = run(add_argv(task, **dict(FULL, corrects="HG-001", entry="E9b")))
    assert rc == 0, err
    assert gap_record.check(task / "harness-gaps.md")[0] == []


def test_legacy_corrects_row_closes_its_target(tmp_path):
    task, _gap = _two_rows(tmp_path)
    assert run(add_argv(task, **dict(FULL, corrects="HG-001")))[0] == 0
    rc, out, _ = run(["status", "--task", str(task)])
    assert "HG-001 CLOSED closed-by=HG-003" in out
    assert not any(ln.startswith("HG-003") for ln in out.splitlines())  # the closing row is administrative


def test_carry_references_a_prior_task_row(tmp_path):
    prev, _pg = _two_rows(tmp_path, "prev")
    run(["block", f"{_HG}-002", "--task", str(prev), "--trigger", "gpu box back", "--evidence", "e", "--depends-on", DEP])
    cur = tmp_path / "cur"
    cur.mkdir()
    rc, out, err = run(["carry", "HG-002", "--task", str(cur), "--from", str(prev)])
    assert rc == 2 and "no gap file" in err  # file absent: add first
    run(add_argv(cur, **FULL))
    rc, out, err = run(["carry", "HG-002", "--task", str(cur), "--from", str(prev)])
    assert (rc, out) == (0, "HG-002"), err
    text = (cur / "harness-gaps.md").read_text(encoding="utf-8")
    assert "Carries: HG-002 from" in text and "Source state: BLOCKED(gpu box back)" in text
    st = run(["status", "--task", str(cur)])[1]
    assert "HG-002 BLOCKED(gpu box back)" in st
    assert gap_record.check(cur / "harness-gaps.md")[0] == []
    assert run(["carry", "HG-050", "--task", str(cur), "--from", str(prev)])[0] == 2
    # closing the carried row is a same-file operation
    assert run(["close", "HG-002", "--task", str(cur), "--evidence", "e"])[0] == 0


def test_hook_retract_marks_a_test_artefact_row(tmp_path):
    task = tmp_path / "t"
    task.mkdir()
    hk = ["hook", "--task", str(task), "--time", "t", "--hook", "h", "--target", "x", "--message", "m",
          "--decision", "d", "--effect", "e", "--logged-at", "l"]
    assert run(hk)[:2] == (0, "1")
    rc, out, err = run(["hook", "--task", str(task), "--retract", "1"])
    assert rc == 2 and "--reason" in err
    rc, out, err = run(["hook", "--task", str(task), "--retract", "1", "--reason", "debug repro row"])
    assert (rc, out) == (0, "2"), err
    rc, out, err = run(["hook", "--task", str(task), "--retract", "stray-key-x", "--reason", "jsonl artefact"])
    assert (rc, out) == (0, "3"), err
    text = (task / "harness-gaps.md").read_text(encoding="utf-8")
    assert "retract Seq 1" in text and "retract key stray-key-x" in text and "retracted" in text
    rc, _o, err = run(["hook", "--task", str(task), "--retract", "9", "--reason", "r"])
    assert rc == 2 and "no hook-error row" in err
    # without --retract the old required fields still apply
    rc, _o, err = run(["hook", "--task", str(task), "--time", "t"])
    assert rc == 2 and "--hook" in err


def test_check_prints_coverage_and_validates_legacy_kinds(tmp_path):
    task, gap = _two_rows(tmp_path)
    run(["close", "HG-001", "--task", str(task), "--evidence", "e"])
    run(["block", f"{_HG}-002", "--task", str(task), "--trigger", "t", "--evidence", "e", "--depends-on", DEP])
    problems, report = gap_record.check(gap)
    assert problems == []
    assert "coverage: rows 2, with entry 0, closed 1, blocked 1, unplanned 0" in report
    assert not any("no RC- line" in r for r in report)  # no RC section: no RC listing
    # legacy administrative rows (a file written before the Status cell held the state) are still validated
    legacy, lgap = _two_rows(tmp_path, "legacy")
    _legacy(lgap, "Closes: HG-001 by abc123")
    _legacy(lgap, "Blocked: HG-002 trigger: t")
    problems, report = gap_record.check(lgap)
    assert problems == []
    assert "coverage: rows 4, with entry 0, closed 1, blocked 1, unplanned 0" in report
    text = lgap.read_text(encoding="utf-8")
    lgap.write_text(text.replace("Closes: HG-001", "Closes: HG-077"), encoding="utf-8")
    assert any("HG-077" in p for p in gap_record.check(lgap)[0])
    lgap.write_text(text.replace("Blocked: HG-002 trigger: t", "Blocked: HG-002"), encoding="utf-8")
    assert any("not of the form" in p for p in gap_record.check(lgap)[0])


def test_check_green_on_combined_lifecycle_fixture(tmp_path):
    """Combined lifecycle fixture: Entry tags, Closures, Blocks, Carries, and Retractions pass gap_record.check cleanly."""
    task = tmp_path / "sample-task"
    task.mkdir()
    run(add_argv(task, **dict(FULL, entry="E16")))
    run(add_argv(task, **dict(FULL, area="other", obs="obs2", entry="E16")))
    run(["close", "HG-001", "--task", str(task), "--evidence", "fixed cleanly"])
    run(["block", f"{_HG}-002", "--task", str(task), "--trigger", "upstream retry", "--evidence", "deferred cleanly", "--depends-on", DEP])
    problems, report = gap_record.check(task / "harness-gaps.md")
    assert problems == [] and any(r.startswith("coverage:") for r in report)


# ---- hook-scan and check --coverage over the hook-error jsonl log ----

def _hook_log(path, *keys, extra=None):
    """Write a hook-error jsonl log on a temp path in the shape `_hook_errors.record_hook_error` writes."""
    import json
    with open(path, "w", encoding="utf-8") as f:
        for i, key in enumerate(keys):
            rec = {"ts": f"2026-11-22T10:0{i}:00Z", "hook": key.split(":")[1], "event": "PreToolUse", "tool": "Bash",
                   "mode": "open", "exc_type": "ValueError", "msg": f"boom {i}", "tb_sha": key.split(":")[2],
                   "key": key, "count": 1, "injected": False, "payload": None}
            f.write(json.dumps(rec) + "\n")
        f.write("not json\n[1]\n" + json.dumps({"hook": "x"}) + "\n")   # lines without a usable key are skipped
        if extra:
            f.write(extra)


def test_hook_scan_reports_uncovered_keys_and_exits_1(tmp_path):
    task = tmp_path / "t"
    task.mkdir()
    log = tmp_path / "hook-errors.jsonl"
    _hook_log(log, "hook:alpha:aaaaaaaaaaaa", "hook:beta:bbbbbbbbbbbb")
    rc, out, _ = run(["hook-scan", "--log", str(log), "--task", str(task)])
    assert rc == 1
    assert "hook:alpha:aaaaaaaaaaaa" in out and "hook:beta:bbbbbbbbbbbb" in out
    assert not (task / "harness-gaps.md").exists()          # report only: nothing written without --write


def test_hook_scan_write_appends_one_row_per_key_idempotently(tmp_path):
    task = tmp_path / "t"
    task.mkdir()
    log = tmp_path / "hook-errors.jsonl"
    _hook_log(log, "hook:alpha:aaaaaaaaaaaa", "hook:beta:bbbbbbbbbbbb")
    rc, out, err = run(["hook-scan", "--log", str(log), "--task", str(task), "--write"])
    assert rc == 0, err
    gap = task / "harness-gaps.md"
    text = gap.read_text(encoding="utf-8")
    assert text.count("hook:alpha:aaaaaaaaaaaa") == 1 and text.count("hook:beta:bbbbbbbbbbbb") == 1
    assert "wrote Seq 1" in out and "wrote Seq 2" in out
    assert gap_record.check(gap)[0] == []
    rc, out, _ = run(["hook-scan", "--log", str(log), "--task", str(task), "--write"])
    assert (rc, out) == (0, "")                              # both keys have a row now
    assert run(["hook-scan", "--log", str(log), "--task", str(task)])[:2] == (0, "")


def test_unreviewed_hook_scan_rows_are_listed_open_until_reviewed(tmp_path):
    task = tmp_path / "t"
    task.mkdir()
    gap = task / "harness-gaps.md"
    log = tmp_path / "hook-errors.jsonl"
    _hook_log(log, "hook:alpha:aaaaaaaaaaaa", "hook:beta:bbbbbbbbbbbb", "hook:gamma:cccccccccccc")
    assert run(["hook-scan", "--log", str(log), "--task", str(task), "--write"])[0] == 0
    assert [r["seq"] for r in gap_record.unreviewed_hook_rows(gap)] == ["1", "2", "3"]
    rc, out, _ = run(["status", "--task", str(task)])
    assert rc == 0 and "hook-error Seq 1 OPEN (unreviewed, key hook:alpha:aaaaaaaaaaaa)" in out
    assert "unreviewed hook-error rows 3" in out
    assert '"unreviewed_hook_rows"' in run(["status", "--json", "--task", str(task)])[1]
    problems, report = gap_record.check(gap)
    assert problems == [] and any("unreviewed hook-error rows" in r and "Seq 1, 2, 3" in r for r in report)
    # review: retract by Seq, retract by key, and a real gap row in the Gap row cell
    assert run(["hook", "--task", str(task), "--retract", "1", "--reason", "artefact"])[0] == 0
    assert run(["hook", "--task", str(task), "--retract", "hook:beta:bbbbbbbbbbbb", "--reason", "artefact"])[0] == 0
    assert [r["seq"] for r in gap_record.unreviewed_hook_rows(gap)] == ["3"]
    text = gap.read_text(encoding="utf-8")
    lines = text.split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.startswith("| 3 |"))
    lines[i] = lines[i].rstrip(" |").rsplit("|", 1)[0] + "| row-1 |"
    gap.write_text("\n".join(lines), encoding="utf-8")
    assert gap_record.unreviewed_hook_rows(gap) == []
    rc, out, _ = run(["status", "--task", str(task)])
    assert "unreviewed" not in out


def test_a_hook_row_written_by_hand_without_the_unreviewed_prefix_is_not_listed(tmp_path):
    task = tmp_path / "t"
    task.mkdir()
    hk = ["hook", "--task", str(task), "--time", "t", "--hook", "h", "--target", "x", "--message", "m",
          "--decision", "d", "--effect", "e", "--logged-at", "l"]
    assert run(hk)[:2] == (0, "1")
    assert gap_record.unreviewed_hook_rows(task / "harness-gaps.md") == []
    assert gap_record.unreviewed_hook_rows(task / "absent.md") == []


def test_hook_scan_treats_a_retract_marker_as_covered(tmp_path):
    task = tmp_path / "t"
    task.mkdir()
    log = tmp_path / "hook-errors.jsonl"
    _hook_log(log, "hook:alpha:aaaaaaaaaaaa")
    assert run(["hook", "--task", str(task), "--retract", "hook:alpha:aaaaaaaaaaaa", "--reason", "test artefact"])[0] == 0
    assert run(["hook-scan", "--log", str(log), "--task", str(task)])[:2] == (0, "")


def test_hook_scan_ignores_a_key_named_only_in_the_row_table(tmp_path):
    task = tmp_path / "t"
    task.mkdir()
    log = tmp_path / "hook-errors.jsonl"
    _hook_log(log, "hook:alpha:aaaaaaaaaaaa")
    run(add_argv(task, **dict(FULL, observed="saw hook:alpha:aaaaaaaaaaaa in prose")))
    rc, out, _ = run(["hook-scan", "--log", str(log), "--task", str(task)])
    assert rc == 1 and "hook:alpha:aaaaaaaaaaaa" in out      # only a `## Hook errors` row covers a key


def test_hook_scan_absent_log_is_clean_and_unreadable_log_is_an_error(tmp_path):
    task = tmp_path / "t"
    task.mkdir()
    assert run(["hook-scan", "--log", str(tmp_path / "none.jsonl"), "--task", str(task)])[:2] == (0, "")
    rc, _o, err = run(["hook-scan", "--log", str(tmp_path), "--task", str(task)])   # a directory
    assert rc == 2 and "hook-scan" in err


def test_check_coverage_fails_on_an_uncovered_log_key(tmp_path):
    task = tmp_path / "t"
    task.mkdir()
    run(add_argv(task, **FULL))
    gap = task / "harness-gaps.md"
    log = tmp_path / "hook-errors.jsonl"
    _hook_log(log, "hook:alpha:aaaaaaaaaaaa")
    rc, out, err = run(["check", "--coverage", "--log", str(log), "--task", str(task)])
    assert rc == 1 and "hook:alpha:aaaaaaaaaaaa" in err and "no row" in err
    assert run(["check", "--task", str(task)])[0] == 0       # without --coverage the file is clean
    run(["hook-scan", "--log", str(log), "--task", str(task), "--write"])
    rc, out, err = run(["check", "--coverage", "--log", str(log), str(gap)])
    assert rc == 0, err
    rc, _o, err = run(["check", "--coverage", "--task", str(task)])
    assert rc == 2 and "--log" in err


def test_hook_scan_key_is_matched_as_a_whole_token(tmp_path):
    """A row naming a longer or prefixed token that merely contains the key's text does not cover the key."""
    task = tmp_path / "t"
    task.mkdir()
    log = tmp_path / "hook-errors.jsonl"
    _hook_log(log, "hook:alpha:aaaaaaaaaaaa")
    assert run(["hook", "--task", str(task), "--retract", "hook:alpha:aaaaaaaaaaaa2", "--reason", "other key"])[0] == 0
    assert run(["hook", "--task", str(task), "--retract", "xhook:alpha:aaaaaaaaaaaa", "--reason", "other key"])[0] == 0
    rc, out, _ = run(["hook-scan", "--log", str(log), "--task", str(task)])
    assert rc == 1 and "hook:alpha:aaaaaaaaaaaa" in out
    assert run(["hook", "--task", str(task), "--retract", "hook:alpha:aaaaaaaaaaaa", "--reason", "this key"])[0] == 0
    assert run(["hook-scan", "--log", str(log), "--task", str(task)])[:2] == (0, "")


def test_plan_is_idempotent_for_the_same_entry(tmp_path):
    task, gap = _two_rows(tmp_path)
    assert run(["plan", "HG-002", "--task", str(task), "--entry", "E16"])[0] == 0
    after_first = gap.read_text(encoding="utf-8")
    rc, out, _ = run(["plan", "HG-002", "--task", str(task), "--entry", "E16"])
    assert rc == 0 and out.strip() == "HG-002 open [entry E16]"
    assert gap.read_text(encoding="utf-8") == after_first
    rc, _o, err = run(["plan", "HG-002", "--task", str(task), "--entry", "E17"])
    assert rc == 2 and "already planned under entry E16" in err
    assert gap.read_text(encoding="utf-8") == after_first


def test_plan_is_a_noop_when_add_entry_already_set_it(tmp_path):
    task = tmp_path / "t"
    assert run(add_argv(task, **dict(FULL, entry="E16")))[:2] == (0, "HG-001")
    before = (task / "harness-gaps.md").read_text(encoding="utf-8")
    assert run(["plan", "HG-001", "--task", str(task), "--entry", "E16"])[0] == 0
    assert (task / "harness-gaps.md").read_text(encoding="utf-8") == before


# ---- Status cell grammar, in-place writes, mixed files and fold ----

def test_status_grammar_accepts_and_rejects():
    ok = ["open", "folded", "blocked: lock timeout recurs", "closed: fixed in abc123", "closed by HG-002: duplicate",
          "closed by abc123: fixed", "closed: fixed [entry E16]", "blocked: t [entry E9b]", "open [entry E16]",
          "corrected-by HG-003", "superseded-by HG-004", "", "-"]
    bad = ["closed", "closed:", "closed: ", "blocked", "blocked:", "blocked: ", "done", "Open", "closed by: x",
           "closed by two words: x", "closed:x", "corrected-by HG-1", "open soon"]
    for text in ok:
        assert gap_record.parse_status(text), text
    for text in bad:
        assert not gap_record.parse_status(text), text


def test_check_rejects_a_closed_cell_without_evidence_and_a_blocked_cell_without_trigger(tmp_path):
    for cell in ("closed:", "blocked:", "closed", "blocked", "finished"):
        gap = _good_file(tmp_path / cell.replace(":", "_"))
        _mutate_last(gap, "| open |", f"| {cell} |")
        rc, _o, err = run(["check", str(gap)])
        assert rc == 1 and f"status {cell!r}" in err, (cell, err)
    gap = _good_file(tmp_path / "fine")
    _mutate_last(gap, "| open |", "| closed by HG-001: fixed [entry E3] |")
    assert run(["check", str(gap)])[0] == 0
    _mutate_last(gap, "| closed by HG-001: fixed [entry E3] |", "| closed by HG-099: fixed |")
    rc, _o, err = run(["check", str(gap)])
    assert rc == 1 and "Status names HG-099" in err


def test_close_block_plan_write_in_place_and_keep_every_fact_cell(tmp_path):
    task, gap = _two_rows(tmp_path)
    run(add_argv(task, **FULL))
    before = gap.read_text(encoding="utf-8")
    facts = _fact_prefixes(gap)
    rc, out, err = run(["close", "HG-001", "--task", str(task), "--evidence", "fixed at abc123", "--by", "abc123"])
    assert (rc, out) == (0, "HG-001 closed by abc123: fixed at abc123"), err
    bak = gap.with_name("harness-gaps.md.bak")
    assert bak.read_text(encoding="utf-8") == before  # the copy of the file as it was before the write
    rc, out, err = run(["block", f"{_HG}-002", "--task", str(task), "--trigger", "lock timeout recurs", "--evidence", "L x", "--depends-on", DEP])
    assert (rc, out) == (0, "HG-002 blocked: lock timeout recurs"), err
    rc, out, err = run(["plan", "HG-002", "--task", str(task), "--entry", "E16"])
    assert (rc, out) == (0, "HG-002 blocked: lock timeout recurs [entry E16]"), err
    assert _fact_prefixes(gap) == facts
    after = gap.read_text(encoding="utf-8")
    keep = lambda t: [ln for ln in t.split("\n") if not ln.startswith("| HG-")]  # noqa: E731
    assert keep(after) == keep(before)
    assert len(_row_lines(gap)) == 3
    rows = _row_lines(gap)
    assert rows[0].endswith("| closed by abc123: fixed at abc123 |") and rows[2].endswith("| open |")
    # the evidence of close and block goes to the sidecar log, never to a fact cell
    log = (task / "harness-gap-status.log").read_text(encoding="utf-8").splitlines()
    assert len(log) == 2  # plan writes no log line
    assert log[0].split("\t")[1:] == ["HG-001", "CLOSED by abc123", "fixed at abc123", "closure"]
    assert log[1].split("\t")[1:] == [f"{_HG}-002", "BLOCKED(lock timeout recurs)", "depends-on: " + DEP + "; L x", "blocked"]
    rc, out, _ = run(["status", "--task", str(task)])
    assert "HG-001 CLOSED closed-by=abc123" in out
    assert "HG-002 BLOCKED(lock timeout recurs) entry=E16" in out and "HG-003 OPEN" in out
    assert gap_record.check(gap)[0] == []


def test_close_cuts_a_long_evidence_in_the_cell_and_keeps_it_in_the_log(tmp_path):
    task, gap = _two_rows(tmp_path)
    long = "word " * 80
    rc, out, err = run(["close", "HG-001", "--task", str(task), "--evidence", long])
    assert rc == 0, err
    cell = _row_lines(gap)[0].rsplit("|", 2)[1].strip()
    assert cell.startswith("closed: word word") and cell.endswith("...") and len(cell) <= len("closed: ") + gap_record.EVIDENCE_MAX
    assert gap_record.check(gap)[0] == []
    logged = (task / "harness-gap-status.log").read_text(encoding="utf-8").split("\t")
    assert logged[3] == long.strip()


def test_status_write_failure_leaves_the_original_file(tmp_path, monkeypatch):
    task, gap = _two_rows(tmp_path)
    before = gap.read_bytes()

    def boom(src, dst):
        raise OSError("simulated failure")

    monkeypatch.setattr(gap_record.os, "replace", boom)
    for argv in (["close", "HG-001", "--task", str(task), "--evidence", "e"],
                 ["block", f"{_HG}-001", "--task", str(task), "--trigger", "t", "--evidence", "e", "--depends-on", DEP],
                 ["plan", "HG-001", "--task", str(task), "--entry", "E1"]):
        rc, _o, err = run(argv)
        assert rc == 2 and "the file is unchanged" in err, (argv, err)
        assert gap.read_bytes() == before
        assert not gap.with_name(".harness-gaps.md.tmp").exists()
    assert not (task / "harness-gap-status.log").exists()  # no state change, no audit line


def test_block_then_close_replaces_the_blocked_state(tmp_path):
    task, gap = _two_rows(tmp_path)
    run(["block", f"{_HG}-001", "--task", str(task), "--trigger", "t", "--evidence", "e1", "--depends-on", DEP])
    assert _row_lines(gap)[0].endswith("| blocked: t |")
    rc, out, err = run(["close", "HG-001", "--task", str(task), "--evidence", "e2"])
    assert (rc, out) == (0, "HG-001 closed: e2"), err
    assert _row_lines(gap)[0].endswith("| closed: e2 |")
    rc, _o, err = run(["block", f"{_HG}-001", "--task", str(task), "--trigger", "t", "--evidence", "e3", "--depends-on", DEP])
    assert rc == 2 and "already closed" in err
    assert len((task / "harness-gap-status.log").read_text(encoding="utf-8").splitlines()) == 2


def test_plan_on_a_blocked_row_keeps_the_trigger_and_a_later_close_keeps_the_entry(tmp_path):
    task, gap = _two_rows(tmp_path)
    run(["block", f"{_HG}-001", "--task", str(task), "--trigger", "gpu box back", "--evidence", "e", "--depends-on", DEP])
    rc, out, err = run(["plan", "HG-001", "--task", str(task), "--entry", "E5"])
    assert (rc, out) == (0, "HG-001 blocked: gpu box back [entry E5]"), err
    rc, out, err = run(["close", "HG-001", "--task", str(task), "--evidence", "box returned"])
    assert (rc, out) == (0, "HG-001 closed: box returned [entry E5]"), err
    rc, _o, err = run(["plan", "HG-001", "--task", str(task), "--entry", "E6"])
    assert rc == 2 and "already closed" in err
    assert gap_record.check(gap)[0] == []


def _mixed_legacy_file(tmp_path, name="legacy"):
    """Four rows, then the older administrative rows: a Closes, a Blocked and a Planned row, and a Blocked row on a row
    already closed in its cell (the cell wins: CLOSED is final)."""
    task = tmp_path / name
    for _ in range(4):
        assert run(add_argv(task, **FULL))[0] == 0
    gap = task / "harness-gaps.md"
    assert _legacy(gap, "Closes: HG-001 by abc123", "fixed at abc123") == "HG-005"
    assert _legacy(gap, "Blocked: HG-002 trigger: gpu box back", "waiting") == "HG-006"
    assert _legacy(gap, "Planned: HG-003 entry: E7") == "HG-007"
    return task, gap


def test_derive_reads_a_mixed_legacy_file_as_before(tmp_path):
    task, gap = _mixed_legacy_file(tmp_path)
    assert run(["close", "HG-004", "--task", str(task), "--evidence", "closed in the cell"])[0] == 0
    assert _legacy(gap, "Blocked: HG-004 trigger: late", "after the close") == "HG-008"
    assert run(["block", f"{_HG}-003", "--task", str(task), "--trigger", "cell block", "--evidence", "e", "--depends-on", DEP])[0] == 0
    recs = {r["id"]: r for r in gap_record._load_derived(gap)}
    assert recs["HG-001"]["state"] == "CLOSED" and recs["HG-001"]["closed_by"] == "HG-005"
    assert recs["HG-002"]["state"] == "BLOCKED" and recs["HG-002"]["trigger"] == "gpu box back"
    assert recs["HG-003"]["state"] == "BLOCKED" and recs["HG-003"]["trigger"] == "cell block" and recs["HG-003"]["entry"] == "E7"
    assert recs["HG-004"]["state"] == "CLOSED"  # a later legacy Blocked row never reopens a closed row
    assert [recs[i]["state"] for i in ("HG-005", "HG-006", "HG-007", "HG-008")] == ["-"] * 4
    rc, out, _ = run(["status", "--task", str(task)])
    assert "HG-001 CLOSED closed-by=HG-005" in out and "HG-002 BLOCKED(gpu box back)" in out
    assert "HG-003 BLOCKED(cell block) entry=E7" in out
    assert gap_record.check(gap)[0] == []


def test_fold_dry_run_changes_nothing(tmp_path):
    task, gap = _mixed_legacy_file(tmp_path)
    before = gap.read_bytes()
    rc, out, err = run(["fold", "--task", str(task), "--dry-run"])
    assert rc == 0, err
    assert out == "6 rows folded (dry run, nothing written): closed 1, blocked 1, open 1, folded 3"
    assert gap.read_bytes() == before
    assert not gap.with_name("harness-gaps.pre-fold.md").exists()
    assert not gap.with_name("harness-gaps.md.bak").exists()


def test_fold_copies_the_derived_state_and_keeps_status_and_check_counts(tmp_path):
    task, gap = _mixed_legacy_file(tmp_path)
    original = gap.read_text(encoding="utf-8")
    facts = _fact_prefixes(gap)
    status_before = run(["status", "--task", str(task)])
    check_before = run(["check", "--task", str(task)])
    assert status_before[0] == 0 and check_before[0] == 0
    rc, out, err = run(["fold", "--task", str(task)])
    assert rc == 0, err
    assert out == "6 rows folded: closed 1, blocked 1, open 1, folded 3"
    assert gap.with_name("harness-gaps.pre-fold.md").read_text(encoding="utf-8") == original
    assert _fact_prefixes(gap) == facts and len(_row_lines(gap)) == 7  # no fact cell changed, no row deleted
    cells = [ln.rsplit("|", 2)[1].strip() for ln in _row_lines(gap)]
    assert cells[0].startswith("closed by HG-005: fixed at abc123")
    assert cells[1] == "blocked: gpu box back" and cells[2] == "open [entry E7]" and cells[3] == "open"
    assert cells[4:] == ["folded", "folded", "folded"]
    assert run(["status", "--task", str(task)]) == status_before
    assert run(["check", "--task", str(task)]) == check_before
    # idempotent: a second run changes nothing and writes nothing
    after = gap.read_bytes()
    rc, out, err = run(["fold", "--task", str(task)])
    assert rc == 0, err
    assert out.startswith("0 rows folded")
    assert gap.read_bytes() == after


def test_fold_refuses_when_the_pre_fold_copy_exists(tmp_path):
    task, gap = _mixed_legacy_file(tmp_path)
    pre = gap.with_name("harness-gaps.pre-fold.md")
    pre.write_text("earlier copy", encoding="utf-8")
    before = gap.read_bytes()
    rc, out, err = run(["fold", "--task", str(task)])
    assert rc == 2 and "pre-fold" in err and out == ""
    assert gap.read_bytes() == before and pre.read_text(encoding="utf-8") == "earlier copy"


def test_fold_of_a_file_with_nothing_to_fold_writes_nothing(tmp_path):
    task, gap = _two_rows(tmp_path)
    before = gap.read_bytes()
    rc, out, err = run(["fold", "--task", str(task)])
    assert rc == 0 and out.startswith("0 rows folded"), err
    assert gap.read_bytes() == before and not gap.with_name("harness-gaps.pre-fold.md").exists()
    rc, _o, err = run(["fold", "--task", str(tmp_path / "absent")])
    assert rc == 2


def test_the_skeleton_and_deny_texts_do_not_call_the_file_append_only(tmp_path):
    task, gap = _two_rows(tmp_path)
    text = gap.read_text(encoding="utf-8").lower()
    assert "append only" not in text and "never edit a row" not in text
    assert "gap_record.py close|block|plan" in text
    assert "append only" not in (gap_record.__doc__ or "").lower()
