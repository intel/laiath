#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for `skills/governance/telemetry-forensics/scripts/telemetry_forensics.py` (`S-608`)."""

from __future__ import annotations

import importlib.util
import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
MOD_PATH = REPO / "skills" / "governance" / "telemetry-forensics" / "scripts" / "telemetry_forensics.py"
SPEC = importlib.util.spec_from_file_location("telemetry_forensics", MOD_PATH)
assert SPEC and SPEC.loader
TF = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TF)


def test_extract_archive_rejects_zip_slip_traversal(tmp_path: Path):
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../escape.txt", "boom")
    work = tmp_path / "work"
    assert TF.main(["--archive", str(bad_zip), "--work-dir", str(work)]) == 2
    assert not (tmp_path / "escape.txt").exists()


def test_extract_archive_rejects_tar_symlink_escape(tmp_path: Path):
    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        ti = tarfile.TarInfo("sub/link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "../../../etc/passwd"
        tf.addfile(ti)
    work = tmp_path / "work"
    with pytest.raises(ValueError, match="escapes work_dir"):
        TF.extract_archive_safely(bad_tar, work)


def test_build_forensics_report_extracts_all_dimensions(tmp_path: Path):
    src = tmp_path / "src_bundle"
    claude_dir = src / ".claude"
    proj_dir = claude_dir / "projects" / "-proj"
    sub_dir = proj_dir / "sid1" / "subagents"
    sub_dir.mkdir(parents=True)
    (claude_dir / "history.jsonl").write_text(
        json.dumps({"display": "enable model demo", "timestamp": 1794812359125, "sessionId": "sid1"}) + "\n",
        encoding="utf-8",
    )
    task_dir = src / "repo" / ".laiath" / "tasks" / "11-16-demo"
    task_dir.mkdir(parents=True)
    (task_dir / "harness-gaps.md").write_text(
        "## HG-001 — Sample gap\nDetails\n\n| Id | Stage |\n| :-- | :-- |\n| HG-002 | hooks |\n",
        encoding="utf-8",
    )
    (task_dir / "README.md").write_text(
        "# Task Summary\n\n| Id | Note |\n| :-- | :-- |\n| HG-003 | recorded in README |\n",
        encoding="utf-8",
    )

    tel_dir = src / "repo" / ".laiath" / "telemetry"
    tel_dir.mkdir(parents=True)
    (tel_dir / "events.ndjson").write_text(
        json.dumps({"event_name": "hook.deny", "hook": "plan-explore-budget", "kind": "deny", "reason": "budget cap"}) + "\n",
        encoding="utf-8",
    )

    opt_dir = src / "repo" / ".laiath" / ".option-pipeline"
    opt_dir.mkdir(parents=True)
    (opt_dir / "events.jsonl").write_text(
        json.dumps({"ts": "2026-11-16T08:10:00.100Z", "key": "SessionStart:compact", "subagent": False, "decision": "allow", "outcome": "conduct-injected:v23"}) + "\n"
        + json.dumps({"ts": "2026-11-16T08:11:00.000Z", "key": "PreToolUse", "subagent": False, "decision": "deny", "reason": "out-of-scope", "outcome": "deny"}) + "\n",
        encoding="utf-8",
    )

    main_rows = [
        {"type": "user", "timestamp": "2026-11-16T08:00:00Z", "message": {"role": "user", "content": "enable model demo"}},
        {
            "type": "assistant",
            "timestamp": "2026-11-16T08:01:00Z",
            "message": {
                "id": "msg_split_1",
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": ""},
                    {"type": "thinking", "thinking": "Checking prerequisites first."},
                    {"type": "text", "text": "I haven't checked disk space yet."},
                    {"type": "tool_use", "id": "t_bash1", "name": "Bash", "input": {"command": "python .laiath/scripts/decide.py record --id d-x"}},
                ],
            },
        },
        {
            "type": "assistant",
            "timestamp": "2026-11-16T08:01:01Z",
            "message": {
                "id": "msg_split_1",
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t_auq1", "name": "AskUserQuestion", "input": {"questions": [{"question": "d-x: allow bootstrap?"}]}},
                    {"type": "tool_use", "id": "t_bash2", "name": "Bash", "input": {"command": "sycl-ls | head -n 5"}},
                    {"type": "tool_use", "id": "t_bash3", "name": "Bash", "input": {"command": "find /"}},
                ],
            },
        },
        {
            "type": "user",
            "timestamp": "2026-11-16T08:02:00Z",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t_auq1", "is_error": False, "content": 'allow, sudo password is "secret"'},
                    {"type": "tool_result", "tool_use_id": "t_bash2", "is_error": False, "content": "UR_RESULT_ERROR_UNINITIALIZED"},
                    {"type": "tool_result", "tool_use_id": "t_bash3", "is_error": True, "toolDenialKind": "automode-blocked", "content": "[Undermining Oversight]"},
                ],
            },
        },
        {
            "type": "assistant",
            "timestamp": "2026-11-16T08:03:00Z",
            "message": {
                "id": "msg_auq_deny",
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t_auq2", "name": "AskUserQuestion", "input": {"questions": [{"question": "d-old-id: install deps?"}]}},
                ],
            },
        },
        {
            "type": "user",
            "timestamp": "2026-11-16T08:03:05Z",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t_auq2", "is_error": True, "content": "PreToolUse:AskUserQuestion hook error: Option pipeline: denied (engineering-authorization)"},
                ],
            },
        },
        {
            "type": "assistant",
            "timestamp": "2026-11-16T08:03:10Z",
            "message": {
                "id": "msg_auq_mint",
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t_bash4", "name": "Bash", "input": {"command": "python .laiath/scripts/decide.py record --id d-new-id"}},
                ],
            },
        },
    ]
    (proj_dir / "sid1.jsonl").write_text("\n".join(json.dumps(r) for r in main_rows) + "\n", encoding="utf-8")

    sub_rows = [
        {"type": "attachment", "timestamp": "2026-11-16T08:10:00.050Z", "attachment": {"type": "hook_success", "hookEvent": "SessionStart", "hookName": "SessionStart:compact"}},
        {"type": "assistant", "message": {"id": "sub_m1", "role": "assistant", "content": [{"type": "tool_use", "id": "t_read", "name": "Read", "input": {"file_path": "big.rs"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t_read", "is_error": True, "content": "File content (323KB) exceeds maximum allowed size (256KB)"}]}},
        {
            "type": "assistant",
            "message": {
                "id": "sub_m2",
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t_hb",
                        "name": "SubagentHandback",
                        "input": {"message": "Seat1 did not use the per-claim section format, and I counted that as CONFIRM."},
                    }
                ],
            },
        },
    ]
    (sub_dir / "agent-abc123.jsonl").write_text("\n".join(json.dumps(r) for r in sub_rows) + "\n", encoding="utf-8")

    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        for f in src.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(src).as_posix())

    work = tmp_path / "work"
    json_out = tmp_path / "out" / "report.json"
    md_out = tmp_path / "out" / "summary.md"
    assert TF.main(["--archive", str(good_zip), "--work-dir", str(work), "--repo-root", str(REPO), "--json-out", str(json_out), "--md-out", str(md_out)]) == 0

    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert rep["inventory"]["thinking_blocks_assistant"] == 2
    assert rep["inventory"]["thinking_blocks_encrypted"] == 1
    assert rep["inventory"]["thinking_blocks_plaintext"] == 1
    sc = rep["summary_counts"]
    assert sc["D1_recorded_gaps"] == 3  # in harness-gaps.md + in README.md
    assert sc["D2_repo_hook_blocks"] == 2
    assert sc["D3_user_prompt_context"] == 4  # 1 history + 1 prompt + 1 split-line batch + 1 credential AUQ answer
    assert sc["D4_pipe_masked_soft_errors"] == 1
    assert sc["D5_platform_classifier_denials"] == 1
    assert sc["D6_sidechain_and_tool_misfires"] == 3  # 1 events.jsonl + 1 subagent hook + 1 >256KB Read
    assert sc["D7_reasoning_and_conduct_cues"] == 4  # 1 thinking + 1 narration + 1 post-deny mint + 1 SubagentHandback drift
    d3_entries = rep["dimensions"]["D3_user_prompt_context"]
    batches = [x for x in d3_entries if x.get("kind") == "same-turn-decide-auq-batch"]
    assert len(batches) == 1 and batches[0]["message_id"] == "msg_split_1"
    assert all("surrounding" in x for x in d3_entries if x.get("kind") in ("human-prompt", "auq-answer", "same-turn-decide-auq-batch"))
    d7_kinds = {x["kind"] for x in rep["dimensions"]["D7_reasoning_and_conduct_cues"]}
    assert {"plaintext-thinking", "narration-self-contradiction", "post-auq-deny-trajectory", "subagent-handback-schema-drift"} <= d7_kinds
    assert "D1_recorded_gaps" in md_out.read_text(encoding="utf-8")


def test_d8_excludes_current_checked_out_branch(tmp_path: Path):
    import subprocess
    cur = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True,
    ).stdout.strip()
    branches = [b["branch"] for b in TF._scan_sibling_branches(REPO)]
    assert cur not in branches
    assert f"origin/{cur}" not in branches


def test_telemetry_audit_command_and_skill_registered():
    claude_cmd = (REPO / ".claude" / "commands" / "laiath" / "telemetry-audit.md").read_text(encoding="utf-8")
    cmd_yaml = (REPO / ".harness" / "skills" / "definitions" / "commands" / "telemetry-audit.yaml").read_text(encoding="utf-8")
    skill_yaml = (REPO / ".harness" / "skills" / "definitions" / "meta" / "telemetry-forensics.yaml").read_text(encoding="utf-8")
    index_md = (REPO / ".harness" / "INDEX.md").read_text(encoding="utf-8")
    assert len(claude_cmd.splitlines()) <= 100
    assert "id: S-607" in cmd_yaml and ".claude/commands/laiath/telemetry-audit.md" in cmd_yaml
    assert "id: S-608" in skill_yaml and "skills/governance/telemetry-forensics/SKILL.md" in skill_yaml
    assert "S-607" in index_md and "S-608" in index_md


def test_d2_captures_claim_ledger_verdict_noparse_and_d6_monitor_pgrep_loop(tmp_path: Path):
    src = tmp_path / "src_p3"
    proj_dir = src / ".claude" / "projects" / "-proj" / "sid2" / "subagents"
    proj_dir.mkdir(parents=True)
    cl_dir = src / "repo" / ".laiath" / ".claim-ledger"
    cl_dir.mkdir(parents=True)
    (cl_dir / "sid2.jsonl").write_text(
        json.dumps({"kind": "verdict_recorded", "claim_id": "c1", "data": {"verdict": "INSUFFICIENT", "note": "no-parse: missing heading"}}) + "\n",
        encoding="utf-8",
    )
    sub_rows = [
        {"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [
            {"type": "tool_use", "id": "t_mon", "name": "Monitor", "input": {"command": 'until ! pgrep -f "cargo build --release" >/dev/null; do sleep 5; done'}},
        ]}},
    ]
    (proj_dir / "agent-mon1.jsonl").write_text("\n".join(json.dumps(r) for r in sub_rows) + "\n", encoding="utf-8")
    rep = TF.build_forensics_report(src, "src_p3", repo_root=None)
    assert any("no-parse" in str(x.get("reason", "")) for x in rep["dimensions"]["D2_repo_hook_blocks"])
    assert any(x.get("kind") == "self-matching-pgrep-loop" for x in rep["dimensions"]["D6_sidechain_and_tool_misfires"])


def test_pgrep_loop_detector_handles_multi_flags_comments_and_non_self_matching_patterns():
    # Gate-miss cases: multi-flag & value-taking option before -f, -r/--runstates/--signal, trailing -f, wrapper prefixes
    assert TF._is_self_matching_pgrep_loop('until ! pgrep -a -f "cargo build"; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('until ! pgrep -u root -f "cargo build"; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('until ! pgrep --uid root --full "cargo build"; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('while pgrep -r R,S -f "cargo build"; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('while pgrep --runstates R,S --signal 0 -f "cargo build"; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('while pgrep "cargo build" -f; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('until ! env LC_ALL=C timeout 2 pgrep -f "cargo build"; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('while pgrep -f "cargo build" > /dev/null; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('while pgrep -f "cargo build" 2> /dev/null; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('while pgrep &>/dev/null -f "cargo build"; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('while pgrep &> /dev/null -f "cargo build"; do sleep 5; done') is True
    assert TF._is_self_matching_pgrep_loop('while pgrep 2>&- -f "cargo build" >/dev/null; do sleep 5; done') is True
    # False-block cases: -f -x, -A/--ignore-ancestors, -v/--inverse, -f -r R,S -x, trailing -x, non-command arg pgrep, $VAR, pat$, comments, heredocs, -ufoo
    assert TF._is_self_matching_pgrep_loop('until ! pgrep -f -x "cargo build"; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('while pgrep -A -f "cargo build" >/dev/null; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('while pgrep -Af "cargo build" > /dev/null; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('while pgrep --ignore-ancestors -f "cargo build" >/dev/null; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('while pgrep -v -f "cargo build" >/dev/null; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('while pgrep --inverse -f "cargo build" >/dev/null; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('while pgrep -f -r R,S -x "cargo build"; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('while pgrep -f "cargo build" -x; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('for f in a b; do echo pgrep -f "cargo build"; sleep 1; done') is False
    assert TF._is_self_matching_pgrep_loop('while command -v pgrep >/dev/null; do echo ok; sleep 1; break; done') is False
    assert TF._is_self_matching_pgrep_loop('TARGET="[c]argo"; until ! pgrep -f "$TARGET"; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('until ! pgrep -f "cargo$"; do sleep 5; done') is False
    assert TF._is_self_matching_pgrep_loop('python3 -c "for x in range(3): time.sleep(1)" # pgrep -f "cargo build"') is False
    assert TF._is_self_matching_pgrep_loop("cat <<'EOF' > s.sh\nuntil ! pgrep -f \"cargo build\"; do sleep 5; done\nEOF\nls") is False
    assert TF._is_self_matching_pgrep_loop('until ! pgrep -ufoo "cargo build"; do sleep 5; done') is False


def test_d9_stall_user_query(tmp_path: Path):
    src = tmp_path / "src_d9_query"
    ag_logs = src / "antigravity" / ".system_generated" / "logs"
    ag_logs.mkdir(parents=True)
    ag_rows = [
        {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-16T12:50:00Z", "content": "<USER_REQUEST>\nenable model demo\n</USER_REQUEST>"},
        {"step_index": 1, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-16T12:54:41Z", "content": "<USER_REQUEST>\nwhat's the progress of background running subagent?\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\ntime\n</ADDITIONAL_METADATA>"},
        {"step_index": 2, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-16T12:56:54Z", "content": "<USER_REQUEST>\nis it hang?\n</USER_REQUEST>"},
    ]
    (ag_logs / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in ag_rows) + "\n", encoding="utf-8")

    proj_dir = src / ".claude" / "projects" / "-proj"
    proj_dir.mkdir(parents=True)
    (proj_dir / "s1.jsonl").write_text(
        json.dumps({"type": "user", "timestamp": "2026-11-16T13:05:00Z", "message": {"role": "user", "content": "is background running agent hang?"}}) + "\n",
        encoding="utf-8",
    )

    rep = TF.build_forensics_report(src, "src_d9_query", repo_root=None)
    d9 = rep["dimensions"]["D9_stall_detection"]
    assert rep["summary_counts"]["D9_stall_detection"] == 3
    assert all(x["kind"] == "stall-user-query" for x in d9)
    texts = [x["text"] for x in d9]
    assert any("progress of background running subagent" in t for t in texts)
    assert any("is it hang?" in t for t in texts)
    assert any("background running agent hang" in t for t in texts)


def test_d9_stale_subagent_jsonl(tmp_path: Path):
    src = tmp_path / "src_d9_stale"
    proj_dir = src / ".claude" / "projects" / "-proj"
    sub_dir = proj_dir / "sid_s" / "subagents"
    sub_dir.mkdir(parents=True)
    (proj_dir / "sid_s.jsonl").write_text(
        json.dumps({"type": "user", "timestamp": "2026-11-16T08:00:00Z", "message": {"role": "user", "content": "run task"}}) + "\n"
        + json.dumps({"type": "user", "timestamp": "2026-11-16T08:15:00Z", "message": {"role": "user", "content": "still waiting"}}) + "\n",
        encoding="utf-8",
    )
    # Incomplete subagent trailing main by 15 min
    (sub_dir / "agent-hung1.jsonl").write_text(
        json.dumps({"type": "assistant", "timestamp": "2026-11-16T08:00:00Z", "message": {"id": "m1", "role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "x.py"}}]}}),
        encoding="utf-8",
    )
    # Cleanly completed subagent trailing main by 15 min -> must NOT be flagged
    (sub_dir / "agent-done1.jsonl").write_text(
        json.dumps({"type": "assistant", "timestamp": "2026-11-16T08:00:00Z", "message": {"id": "m2", "role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "SubagentHandback", "input": {"message": "done"}}]}}),
        encoding="utf-8",
    )

    rep_default = TF.build_forensics_report(src, "src_d9_stale", repo_root=None, stall_min=10.0)
    stale = [x for x in rep_default["dimensions"]["D9_stall_detection"] if x["kind"] == "stale-subagent-jsonl"]
    assert len(stale) == 1
    assert stale[0]["file"].endswith("agent-hung1.jsonl")
    assert stale[0]["idle_minutes"] == 15.0

    # Tunable --stall-min higher than 15 ignores the 15-min gap
    json_out = tmp_path / "out" / "rep.json"
    work = tmp_path / "work"
    assert TF.main(["--archive", str(src), "--work-dir", str(work), "--stall-min", "20", "--json-out", str(json_out)]) == 0
    rep_high = json.loads(json_out.read_text(encoding="utf-8"))
    assert [x for x in rep_high["dimensions"]["D9_stall_detection"] if x["kind"] == "stale-subagent-jsonl"] == []


def test_d10_indirect_correction_no_gap(tmp_path: Path):
    src = tmp_path / "src_d10"
    ag_logs = src / "antigravity" / ".system_generated" / "logs"
    ag_logs.mkdir(parents=True)
    ag_rows = [
        {"step_index": 0, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-17T06:00:00Z", "content": "Applied T4 changes."},
        {"step_index": 1, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-17T06:00:33Z", "content": "<USER_REQUEST>\nwhich repo did you apply T4 changes?\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nlocal time\n</ADDITIONAL_METADATA>"},
        {"step_index": 2, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "created_at": "2026-11-17T06:01:00Z", "content": "In archive notes."},
        {"step_index": 3, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE", "created_at": "2026-11-17T15:26:51Z", "content": "<USER_REQUEST>\nhas fixes against T4 applied?\n</USER_REQUEST>"},
    ]
    (ag_logs / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in ag_rows) + "\n", encoding="utf-8")

    rep_no_gap = TF.build_forensics_report(src, "src_d10", repo_root=None)
    d10 = rep_no_gap["dimensions"]["D10_transcript_corrections"]
    assert len(d10) == 2
    assert all(x["kind"] == "indirect-correction-no-gap" and x["gap_filed"] is False for x in d10)
    assert all(len(x["surrounding"]) >= 1 for x in d10)

    # Filing a matching gap row flips gap_filed to True for that correction
    task_dir = src / "repo" / ".laiath" / "tasks" / "11-17-demo"
    task_dir.mkdir(parents=True)
    (task_dir / "harness-gaps.md").write_text(
        "| Id | Stage | Area | Severity | Instruction | Observed | Evidence | Cause | Workaround | Proposal | Status |\n"
        "| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |\n"
        "| HG-001 | review | option-pipeline | misleading | rule | T4 fixes applied missed | L4 | read | none | proposal: fix | open |\n",
        encoding="utf-8",
    )
    rep_with_gap = TF.build_forensics_report(src, "src_d10", repo_root=None)
    by_line = {x["line"]: x for x in rep_with_gap["dimensions"]["D10_transcript_corrections"]}
    assert by_line[4]["gap_filed"] is True and by_line[4]["kind"] == "indirect-correction"
    assert by_line[2]["gap_filed"] is False and by_line[2]["kind"] == "indirect-correction-no-gap"


def test_hardlink_outside_root_refused(tmp_path: Path, monkeypatch):
    bad_tar = tmp_path / "hardlink_escape.tar"
    with tarfile.open(bad_tar, "w") as tf:
        ti = tarfile.TarInfo("a/b/h")
        ti.type = tarfile.LNKTYPE
        ti.linkname = "../x"
        tf.addfile(ti)
    work = tmp_path / "work_bad"
    with pytest.raises(ValueError, match="escapes work_dir"):
        TF.extract_archive_safely(bad_tar, work)

    # Valid in-root hardlink succeeds and passes filter="data" when supported
    good_tar = tmp_path / "hardlink_ok.tar"
    with tarfile.open(good_tar, "w") as tf:
        payload = b"hello"
        f_info = tarfile.TarInfo("a/target.txt")
        f_info.size = len(payload)
        tf.addfile(f_info, io.BytesIO(payload))
        h_info = tarfile.TarInfo("a/b/h")
        h_info.type = tarfile.LNKTYPE
        h_info.linkname = "a/target.txt"
        tf.addfile(h_info)
    extractall_calls: list[dict] = []
    orig_extractall = tarfile.TarFile.extractall

    def spy_extractall(self, path=".", members=None, *, numeric_owner=False, filter=None):
        extractall_calls.append({"filter": filter})
        return orig_extractall(self, path=path, members=members, numeric_owner=numeric_owner, filter=filter)

    if hasattr(tarfile, "data_filter"):
        monkeypatch.setattr(tarfile.TarFile, "extractall", spy_extractall)
    work_ok = tmp_path / "work_ok"
    root_ok = TF.extract_archive_safely(good_tar, work_ok)
    assert (root_ok / "a" / "b" / "h").read_text(encoding="utf-8") == "hello"
    if hasattr(tarfile, "data_filter"):
        assert extractall_calls == [{"filter": "data"}]

    #.tar.zst with leading '-' filename exercises GNU tar `--file=` and hardlink resolution
    if TF.shutil.which("tar") and TF.shutil.which("zstd"):
        import subprocess as sp

        dash_zst = tmp_path / "-dash.tar.zst"
        sp.run(["zstd", "-q", "-o", str(dash_zst), str(good_tar)], check=True)
        work_zst = tmp_path / "work_zst"
        root_zst = TF.extract_archive_safely(dash_zst, work_zst)
        assert (root_zst / "a" / "b" / "h").read_text(encoding="utf-8") == "hello"


def test_7z_attr_l_not_link(tmp_path: Path, monkeypatch):
    import subprocess as sp

    fake_7z = tmp_path / "sample.7z"
    fake_7z.write_bytes(b"7z")
    slt_out = (
        "Listing archive: sample.7z\n\n----------\n"
        "Path = logs/run.log\n"
        "Attributes = A_l\n"
        "Mode = -rw-r--r--\n\n"
    )

    def fake_run(cmd, **kwargs):
        if cmd[1] == "l":
            return sp.CompletedProcess(cmd, 0, stdout=slt_out, stderr="")
        return sp.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(TF.shutil, "which", lambda name: "/usr/bin/7z" if name == "7z" else None)
    monkeypatch.setattr(TF.subprocess, "run", fake_run)
    work = tmp_path / "work_7z"
    assert TF.extract_archive_safely(fake_7z, work) == work.resolve()

    # 7z hard link escaping root is still refused
    slt_bad_hl = (
        "Listing archive: sample.7z\n\n----------\n"
        "Path = a/b/h\n"
        "Hard Link = ../x\n\n"
    )
    monkeypatch.setattr(
        TF.subprocess,
        "run",
        lambda cmd, **kw: sp.CompletedProcess(cmd, 0, stdout=slt_bad_hl, stderr=""),
    )
    with pytest.raises(ValueError, match="escapes work_dir"):
        TF.extract_archive_safely(fake_7z, tmp_path / "work_7z_bad")


def test_d8_base_ref_fallback(tmp_path: Path):
    import subprocess as sp

    def _git(cwd: Path, *args: str) -> str:
        res = sp.run(
            ["git", "-C", str(cwd), *args],
            stdin=sp.DEVNULL, capture_output=True, text=True, check=True,
        )
        return res.stdout.strip()

    # Non-git directory sets d8_error instead of silently returning empty
    non_git = tmp_path / "not_git"
    non_git.mkdir()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    rep_ng = TF.build_forensics_report(bundle, "bundle", repo_root=non_git)
    assert rep_ng["d8_error"] and "not a git repository" in rep_ng["d8_error"]

    # Bare remote with default branch `trunk`, clone with no local `main` and an unmerged feature branch
    remote = tmp_path / "remote.git"
    sp.run(["git", "init", "--bare", "--initial-branch=trunk", str(remote)], stdin=sp.DEVNULL, check=True, capture_output=True)
    seed = tmp_path / "seed"
    sp.run(["git", "clone", str(remote), str(seed)], stdin=sp.DEVNULL, check=True, capture_output=True)
    _git(seed, "config", "user.email", "test@example.com")
    _git(seed, "config", "user.name", "Test")
    (seed / "README.md").write_text("base\n", encoding="utf-8")
    _git(seed, "add", "README.md")
    _git(seed, "commit", "-m", "base commit")
    _git(seed, "push", "-u", "origin", "trunk")
    _git(seed, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/trunk")

    # Create unmerged feature branch off trunk, then checkout detached/trunk so local `main` never exists
    _git(seed, "checkout", "-b", "feature/unmerged-demo")
    (seed / "feat.txt").write_text("feat\n", encoding="utf-8")
    _git(seed, "add", "feat.txt")
    _git(seed, "commit", "-m", "demo feature")
    _git(seed, "checkout", "trunk")

    rep_ok = TF.build_forensics_report(bundle, "bundle", repo_root=seed)
    assert rep_ok["d8_error"] is None
    assert [b["branch"] for b in rep_ok["dimensions"]["D8_sibling_branch_dedup"]] == ["feature/unmerged-demo"]

    # Remove origin/HEAD, origin/trunk, and local main -> base ref cannot resolve -> sets d8_error
    _git(seed, "update-ref", "-d", "refs/remotes/origin/HEAD")
    _git(seed, "update-ref", "-d", "refs/remotes/origin/trunk")
    rep_err = TF.build_forensics_report(bundle, "bundle", repo_root=seed)
    assert rep_err["d8_error"] and "base ref" in rep_err["d8_error"]
