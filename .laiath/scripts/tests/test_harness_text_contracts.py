# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Text contracts of the O-track fixes: what session start injects (AGENTS.md, onboard.md) and that the telemetry
folder is ignored and documented. Plain reads of repository files; stdlib only."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OLD_CLAIM = "`workflow.md` and the `spec/` guideline indexes"


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_agents_md_says_the_hook_injects_workflow_sections_and_spec_indexes_when_present():
    t = _flat(_read("AGENTS.md"))
    assert "the sections of `.laiath/workflow.md` the session needs" in t, t[:600]
    assert "the whole file only as a fallback" in t
    assert "guideline indexes when any exist" in t
    assert ".laiath/workflow.md`, and the `.laiath/spec/` guideline indexes" not in t


def test_onboard_md_says_the_hook_injects_workflow_sections_and_spec_indexes_when_present():
    t = _read(".claude/commands/laiath/onboard.md")
    assert OLD_CLAIM not in t
    line = next(x for x in t.splitlines() if re.match(r"\d+\. Injects", x))
    assert "sections of `workflow.md` the session needs" in line, line
    assert "guideline indexes when any exist" in line, line


def test_the_injection_claims_match_the_hook_source():
    wf_src = _read(".claude/hooks/inject-workflow-context.py")
    gl_src = _read(".claude/hooks/inject-guidelines-context.py")
    assert "def _light_workflow" in wf_src and "if spec_body.getvalue():" in gl_src


def test_telemetry_folder_is_ignored_by_both_gitignore_files():
    assert ".laiath/telemetry/" in _read(".gitignore").splitlines()
    assert "telemetry/" in _read(".laiath/.gitignore").splitlines()


def test_telemetry_files_page_names_the_hook_deny_write_and_the_ignore_line():
    t = _flat(_read("docs/harness/telemetry-files.md"))
    assert "a hook deny" in t and "`.laiath/telemetry/` was added to `.gitignore`" in t
    assert "smoke_plan_write_gate.py" in t


# ---- CLAUDE.md claim and question bullets: numbered steps, one fact per line, runnable example ----

def _bullet_steps(title_start: str) -> tuple[str, list[str]]:
    """(lead line, numbered step lines) of the top-level CLAUDE.md bullet whose line starts with `title_start`."""
    lines = _read("CLAUDE.md").split("\n")
    i = next(k for k, x in enumerate(lines) if x.startswith(title_start))
    lead = lines[i]
    steps = []
    for x in lines[i + 1:]:
        if not x.startswith("  "):
            break
        if not steps and not x.startswith("  1. "):
            lead += " " + x.strip()
        elif x.startswith("    ") and steps:
            steps[-1] += " " + x.strip()
        else:
            steps.append(x)
    return lead, steps


def test_claim_and_question_bullets_are_numbered_steps_in_order():
    for title in ("- **Claim Audit Verification & Escalation", "- **Questions to the user"):
        _lead, steps = _bullet_steps(title)
        assert len(steps) >= 8, (title, len(steps))
        for n, line in enumerate(steps, 1):
            assert line.startswith("  %d. " % n), (title, n, line[:80])


def test_claim_bullet_has_one_registration_path_and_no_call_again_contradiction():
    t = _flat(_read("CLAUDE.md"))
    assert "CLAIMS-YAML: .laiath/tasks/<task>/claims/<agent>-<slug>.yaml" in t
    assert "this is the second call, not a repeat of the first" in t
    assert "name each claim in the `claims` array" not in t
    assert "When your dispatcher call returns and no claim was registered" not in t


def test_question_bullet_stop_applies_to_a_second_denial_of_the_same_record():
    _lead, steps = _bullet_steps("- **Questions to the user")
    step = next(x for x in steps if "A second denial of the same record" in x)
    assert "a question under a new record is a new ask" in step, step


def test_question_bullet_names_the_plan_budget_nowhere_but_plan_card_names_it():
    # rc3: the plan card states the read-only call budget that plan-explore-budget.py enforces.
    src = _read(".claude/hooks/plan-explore-budget.py")
    limit = next(x for x in src.splitlines() if x.startswith("LIMIT = ")).split("=")[1].strip()
    assert "hard-stops read-only calls after %s" % limit in _flat(_read(".claude/agents/plan.md"))


def test_question_example_command_runs_as_written():
    """fix6: the example of the question bullet is executed against decide.py in a scratch pipeline root (exit 0)."""
    import shlex
    import subprocess
    import sys
    import tempfile

    _lead, steps = _bullet_steps("- **Questions to the user")
    step = next(x for x in steps if "Example that runs as written" in x)
    cmd = step.split("`python .laiath/scripts/decide.py record", 1)[1].rsplit("`", 1)[0]
    argv = shlex.split("record" + cmd)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / ".option-pipeline"
        root.mkdir()
        p = subprocess.run([sys.executable, str(ROOT / ".laiath/scripts/decide.py"), "--root", str(root),
                            "--hooks-dir", str(ROOT / ".claude/hooks"), *argv, "--session", "sess-text-contract"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
    assert p.returncode == 0, p.stderr


def test_session_start_preflight_names_a_runnable_host_ready_command():
    """rc5 host_ready.py check requires --task, so the preflight text must name it."""
    src = _read(".claude/hooks/session-start.py")
    assert "host_ready.py check --exec local" not in src
    assert "host_ready.py check --task <task> --exec local" in src


def test_auto_decide_brief_carries_the_question_form():
    t = _flat(_read(".claude/commands/laiath/auto-decide.md"))
    assert 'an approval reads "May I <action>?"' in t
    assert "exactly one `--alt`" in t
    assert 'no option is labelled "(Recommended)"' in t
    assert "a second denial of the same record means stop" in t


def test_option_denial_stop_lines_apply_to_a_second_denial_of_the_same_record():
    t = _read(".claude/hooks/_option_pipeline.py")
    assert "STOP: a 2nd denial of one record ends this ask" in t
    assert "STOP: a 2nd C6 denial of 1 record ends this ask" in t
    assert "a denied question is not re-asked" not in t


def test_passes_signal_ignores_the_server_max_concurrent_flag():
    """`--max-concurrent` (a server flag) is not client concurrency; a client `--concurrency` still is."""
    import importlib.util
    import sys
    sys.path.insert(0, str(ROOT / ".laiath" / "scripts"))
    spec = importlib.util.spec_from_file_location("validation_lint_t", str(ROOT / ".laiath" / "scripts" / "validation_lint.py"))
    vl = importlib.util.module_from_spec(spec)
    sys.modules["validation_lint_t"] = vl
    spec.loader.exec_module(vl)
    server_only = {"cmd": "laiath serve --max-concurrent 4"}
    client = {"cmd": "bench --concurrency 8"}
    assert "client concurrency" not in vl._passes_signals(server_only)
    assert "client concurrency" in vl._passes_signals(client)


def test_workflow_scope_step_does_not_ask_the_user_about_reference_repos():
    # workflow.md 1b defers questions to CLAUDE.md.
    text = (ROOT / ".laiath" / "workflow.md").read_text(encoding="utf-8")
    assert "does not ask the user at intake" in text
    assert "questions to the user are owned by CLAUDE.md" in text
