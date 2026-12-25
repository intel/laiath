# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Text rules for the pr-review agent prompt lines (WP6b; plan.md C2, C3b, C7, D6, D8)."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

NEVER_EDIT = re.compile(r"never edits? PR code", re.I)
NO_GH_WRITE = re.compile(r"no `?gh`? write", re.I)

ANCHORS = {
    ".claude/agents/scope.md": ["PR-SCOPE:", "PR-IMPACT:", "kind: new|fix|perf|change", "verbatim"],
    ".claude/agents/red-team.md": [
        "RED-TEAM-MODE: pr-review",
        "Mode: PR report red-team",
        "report-redteam.md",
        "score-inflation",
        "evidence-stale",
        "test-cannot-fail",
        "garbage-pass",
    ],
    ".claude/agents/debug.md": ["DIAGNOSE-ONLY:", "DIAGNOSIS <case> class=", "diagnosis/<case>.md"],
    ".claude/agents/runner.md": ["PR review runs", "review worktree", "absolute main-checkout path", "--force"],
}
SENTENCE_FILES = list(ANCHORS) + [".claude/agents/check.md"]


def _norm(rel: str) -> str:
    p = ROOT / rel
    parts = [p.read_text(encoding="utf-8")]
    refs_dir = p.parent / "references"
    if p.parent.name in ("laiath", "agents") and refs_dir.is_dir():
        for ref in sorted(refs_dir.glob(f"{p.stem}-*.md")):
            parts.append(ref.read_text(encoding="utf-8"))
    return re.sub(r"\s+", " ", "\n\n".join(parts))


def test_prompt_line_anchors_exist() -> None:
    for rel, anchors in ANCHORS.items():
        text = _norm(rel)
        for a in anchors:
            assert a in text, f"{rel}: missing anchor {a!r}"


def test_never_edit_pr_code_and_no_gh_write_sentences() -> None:
    for rel in SENTENCE_FILES:
        text = _norm(rel)
        assert NEVER_EDIT.search(text), f"{rel}: missing 'never edit(s) PR code' sentence"
        assert NO_GH_WRITE.search(text), f"{rel}: missing 'no gh write' sentence"


def test_runner_never_runs_pr_worktree_scripts_nor_edits_records() -> None:
    text = _norm(".claude/agents/runner.md")
    assert re.search(r"Never run a harness script or driver that lives in the PR worktree", text)
    assert re.search(r"never edit `check-findings\.md` or any run record, and never pass `--force`", text)


def test_check_pr_review_diff_flags() -> None:
    text = _norm(".claude/agents/check.md")
    assert "diff --text --no-ext-diff --no-textconv" in text, "check.md: pr-review diff lacks the safe flags"
    assert "attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904" in text, "check.md: pr-review diff lacks attr.tree"
    assert "git -C <worktree> diff <merge_base>" not in text, "check.md: bare pr-review git diff"
    # positive control: the bare form is what the rule rejects
    assert "git -C <worktree> diff <merge_base>" in "git -C <worktree> diff <merge_base>..<head_sha>"


def test_positive_control_regexes_fail_on_mutated_text() -> None:
    mutated = "this agent may edit the code and post a review"
    assert not NEVER_EDIT.search(mutated)
    assert not NO_GH_WRITE.search(mutated)


# --- WP14c: R0 ask batch, harness-gap route, prerequisite rule (self-contained; WP14d appends after) ---

_PR_REVIEW_MD = ".claude/commands/laiath/pr-review.md"
_PIPELINE_MD = "docs/harness/pr-review-pipeline.md"


def test_r0_single_ask_batch() -> None:
    for rel in (_PR_REVIEW_MD, _PIPELINE_MD):
        text = _norm(rel)
        for needle in ("model_source.py intake", "pr_preflight.py check", "--for r1",
                       "AskUserQuestion", "every `ASK` line verbatim", "--source start-prompt",
                       "RUN-CONFIRM:", "pr_preflight.py fix"):
            assert needle in text, f"{rel}: missing {needle!r}"
        for ask_id in ("run-confirm", "model-source", "gguf-source", "config-source", "target-box"):
            assert ask_id in text, f"{rel}: missing ask id {ask_id!r}"
    assert "Ask the user ONCE" in _norm(_PR_REVIEW_MD)
    assert "pr-run-confirm" in _norm(_PR_REVIEW_MD)
    assert "asks nothing" in _norm(_PR_REVIEW_MD)
    # positive control: text without the batch rule fails the same needle
    assert "every `ASK` line verbatim" not in "ask the user a question per decision"


def test_harness_gap_route_no_ask() -> None:
    text = _norm(_PR_REVIEW_MD)
    for needle in ("gap_record.py add --task", "harness-gaps.md", "REVIEW-VERDICT", "NOT-SCORED",
                   "--judge-list", "fail-unproven", "never an ask", "REGISTRY-SOURCED: <case> <key> <obs>", "REACH_STATIC", "REACH_EXERCISED",
                   "count_kinds"):
        assert needle in text, f"{_PR_REVIEW_MD}: missing {needle!r}"
    pipe = _norm(_PIPELINE_MD)
    for needle in ("REVIEW-VERDICT", "NOT-SCORED", "--judge-list", "fail-unproven", "REACH_UNTRACEABLE"):
        assert needle in pipe, f"{_PIPELINE_MD}: missing {needle!r}"
    assert "INCOMPLETE-HUMAN" not in pipe and "INCOMPLETE-HUMAN" not in text
    import json
    cat = json.loads((ROOT / ".laiath/acceptance-catalog.json").read_text(encoding="utf-8"))
    rows = [r for r in _walk_rows(cat) if r.get("id") == "pr-regress-parity"]
    assert rows and "REACH_STATIC" in rows[0]["rule"] and "REACH_UNTRACEABLE" in rows[0]["rule"]
    assert "harness-gap" not in "ask the user about the bug"


def _walk_rows(node) -> list:
    out: list = []
    if isinstance(node, dict):
        out.append(node)
        for v in node.values():
            out.extend(_walk_rows(v))
    elif isinstance(node, list):
        for v in node:
            out.extend(_walk_rows(v))
    return out


def test_prereq_first_rule() -> None:
    text = _norm(_PR_REVIEW_MD)
    assert "stale `after:` prerequisite" in text
    assert "never `--force`" in text
    assert "DRIVER-FIX <case>" in text
    assert "never types a `LAIATH_GPU_*` variable" in text
    assert "never `--force`" not in "run it again with --force"


# --- WP14d: driver-fix route, runner env from record, registry-sourced criterion change ---


def test_driver_fix_route() -> None:
    dbg = _norm(".claude/agents/debug.md")
    prr = _norm(_PR_REVIEW_MD)
    for rel, text in ((".claude/agents/debug.md", dbg), (_PR_REVIEW_MD, prr)):
        assert "DRIVER-FIX <case>" in text, f"{rel}: missing DRIVER-FIX route"
        assert "wp/WP-V" in text, f"{rel}: missing wp/WP-V"
    assert "Never write a FIX brief on a pr-review task" in dbg
    assert "gap_record.py add --task" in dbg
    # positive control: text without the route fails the same needle
    assert "DRIVER-FIX <case>" not in "write a FIX brief for the driver"


def test_runner_env_from_record() -> None:
    run = _norm(".claude/agents/runner.md")
    for needle in ("pr-run-env.json", "pr_run_env.apply", "pr_preflight.py fix", "never type a `LAIATH_GPU_*` variable",
                   "stale `after:` prerequisite", "never `--force`", "CHILD-ENV scrub=pr-review", "is `INFRA`"):
        assert needle in run, f"runner.md: missing {needle!r}"
    r4 = _norm(_PR_REVIEW_MD)
    assert re.search(r"validation_status\.py probe <task_rel>` before the first HEAD GPU run", r4)
    assert "pr-run-env.json" in r4
    assert "pr-run-env.json" not in "the runner types the variables by hand"


def test_criterion_change_registry_key_review() -> None:
    prr = _norm(_PR_REVIEW_MD)
    for needle in ("REGISTRY-SOURCED: <case> <key> <obs>", "KEY-REVIEW:", "--list-keys", "Neither branch asks the user"):
        assert needle in prr, f"{_PR_REVIEW_MD}: missing {needle!r}"
    plan = _norm(".claude/agents/plan.md")
    i = plan.index("rule already changed once")
    window = plan[i:i + 1500]
    assert "on a pr-review task this rule does not apply" in window
    assert "REGISTRY-SOURCED: <case> <key> <obs>" in window
    assert "pr-review.md R4" in window
    # no pr-review text asks the user about a criterion change
    assert not re.search(r"ask(?:s)? the user[^.]{0,80}criterion", prr + " " + _norm(_PIPELINE_MD), re.I)
    assert not re.search(r"ask the user[^.]{0,80}criterion", "ask the user whether the criterion may change", re.I) is None


def test_r4_runs_from_trusted_checkout() -> None:
    stage = _norm(".laiath/stage-io.json")
    banned = ["in the review worktree:", "dispatch runner in the review worktree", "cwd = the review worktree"]
    for rel in [".claude/commands/laiath/pr-review.md", ".laiath/stage-io.json", ".claude/agents/runner.md",
                "docs/harness/pr-review-pipeline.md"]:
        text = _norm(rel)
        for b in banned:
            assert b not in text, f"{rel}: stale R4 cwd text {b!r}"
    assert "dispatch the execution agent from the main checkout" in stage
    for rel in [".claude/commands/laiath/pr-review.md", ".claude/agents/runner.md"]:
        text = _norm(rel)
        assert "main checkout" in text and "task-dir-outside-root" in text, f"{rel}: R4 cwd rule missing"
    # positive control: the old sentence is what the rule rejects
    assert "dispatch runner in the review worktree" in "then dispatch runner in the review worktree: probe"


def test_ask_record_commands_named() -> None:
    text = _norm(".claude/commands/laiath/pr-review.md")
    for needle in ["record: <command>", "model_source.py add-config", "pr_preflight.py target",
                   "--answer '<answer>'", "'\\''", "pr_preflight.py check <task_rel> --for r1",
                   "--quote '<words>' --source start-prompt"]:
        assert needle in text, f"pr-review.md R0: missing {needle!r}"
    assert '--quote "<words>"' not in text
    assert "add-config" in _norm("docs/harness/pr-review-pipeline.md")
    assert "pr_preflight.py target" in _norm("docs/harness/pr-review-pipeline.md")
    # positive control: text without the record suffix fails the first needle
    assert "record: <command>" not in "ASK <id> <question>"


# --- WPF5a: R7 fix round, publish, verdict grammar ---

_R7_FILES = (_PR_REVIEW_MD, _PIPELINE_MD, ".laiath/stage-io.json")
_OLD_PHRASES = ("REPORT ONLY", "report only", "never posts", "The pipeline never posts", "the PR author fixes")


def test_r7_section_rules_present() -> None:
    prr = _norm(_PR_REVIEW_MD)
    assert "## R7 fix round" in prr
    for needle in ("pr_impact.py scan <task_rel>` is mandatory", "PR-REVIEW-PASS: fix-round", "every round-1 `RTR-*` disposition",
                   "rv-candidates.txt", "(no `--stale`)", "PR-FIX-DIFF: <orig>..<fix>", "fix-weakens",
                   "basis=open-after-fix", "fix-kernel", "fix-grader", "fix-weakens-test", "fix-deletes-cited", "grader-changed",
                   "PR-FIX-CANNOT <id> kernel-source", "exhausted", "publish=failed", "close-original",
                   "CI post-merge job", "reviewer's next session", "The CI job (separate repo, follow-up PR)", "`post-fix=`", "`open=`",
                   "pr_fix.py` is the only writer and the only publisher", "never a grader path", "carries `pr-run-confirm.json` as a `confirm`"):
        assert needle in prr, f"{_PR_REVIEW_MD}: missing {needle!r}"
    assert "a decline is never carried" in prr
    # positive control: text without the scan rule fails the needle
    assert "pr_impact.py scan <task_rel>` is mandatory" not in "R1b: run the scan when convenient"


def test_no_new_r0_and_no_old_report_only_text() -> None:
    for rel in _R7_FILES:
        text = _norm(rel)
        assert "new R0" not in text, f"{rel}: 'new R0' text"
        for ph in _OLD_PHRASES:
            assert ph not in text, f"{rel}: stale phrase {ph!r}"
    # positive control: the old sentence is what the rule rejects
    assert "REPORT ONLY" in "- REPORT ONLY. The pipeline writes"
    assert "new R0" in "A re-pushed PR is a new R0."


def test_six_ask_ids_and_fix_publish_record() -> None:
    for rel in (_PR_REVIEW_MD, _PIPELINE_MD):
        text = _norm(rel)
        for ask_id in ("run-confirm", "model-source", "gguf-source", "config-source", "target-box", "fix-publish"):
            assert ask_id in text, f"{rel}: missing ask id {ask_id!r}"
    prr = _norm(_PR_REVIEW_MD)
    assert "Only the six ids" in prr and "Only the five ids" not in prr
    assert "pr_preflight.py publish-confirm" in prr and "FIX-PUBLISH: <words>" in prr
    assert "publish-confirm <task_rel> --answer allow --quote '<words>' --source start-prompt" in prr
    assert ("publish-confirm <task_rel> --answer allow --quote 'headless run (d-prfix-publish-auth)' "
            "--source headless` at R0b, before R1 (never asked)") in prr


def test_publish_text_rules() -> None:
    for rel in (_PR_REVIEW_MD, _PIPELINE_MD):
        text = _norm(rel)
        for needle in ("publish-protected-ref", "pr-moved", "publish-embargo-binary", "close-original",
                       "publish=failed", "CI post-merge job", "never restarts the review" if rel == _PIPELINE_MD else "not restarted"):
            assert needle in text, f"{rel}: missing {needle!r}"
    stage = _norm(".laiath/stage-io.json")
    assert "pr_fix.py publish" in stage


def test_verdict_grammar_matches_verdict_line() -> None:
    import sys
    sys.path.insert(0, str(ROOT / ".laiath" / "scripts"))
    import review_score
    grammar = ("REVIEW-VERDICT <PASS|FAIL> <verdict> basis=<defect|unproven|open-after-fix|none> head=<sha12> "
               "post-fix=<rounds> original=<sha12>[ open=<n>][ publish=failed]")
    for rel in (_PR_REVIEW_MD, _PIPELINE_MD):
        assert grammar in _norm(rel), f"{rel}: verdict grammar differs from the Score spec"
    base = {"status": "PASS", "verdict": "APPROVE", "fail_basis": None, "head_sha": "a" * 40,
            "round": 1, "original_head_sha": "a" * 40, "open_after_fix": [], "publish": None}
    pat = re.compile(r"^REVIEW-VERDICT (PASS|FAIL) \S+ basis=(defect|unproven|open-after-fix|none) head=[0-9a-f]{12} "
                     r"post-fix=\d+ original=[0-9a-f]{12}( open=\d+)?( publish=failed)?$")
    no_fix = review_score.verdict_line(base)
    assert pat.match(no_fix), no_fix
    assert "post-fix=0" in no_fix
    post = dict(base, round=2, head_sha="b" * 40)
    line = review_score.verdict_line(post)
    assert pat.match(line) and "post-fix=1" in line and "original=" + "a" * 12 in line, line
    bad = dict(base, status="FAIL", verdict="REQUEST-CHANGES", fail_basis="open-after-fix", round=3,
               open_after_fix=["RV-3"], publish={"state": "failed"})
    line = review_score.verdict_line(bad)
    assert pat.match(line) and " open=1" in line and line.endswith(" publish=failed"), line
    # positive control: the old four-token line fails the grammar
    assert not pat.match("REVIEW-VERDICT PASS APPROVE basis=none head=" + "a" * 12)
