# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Text tests for harness instruction files.

Each test reads an instruction file and asserts that a rule is stated. The tests
guard the wording of the pause policy, the gap-recording guidance, the question
rule, the tool fallbacks and the stage skill texts.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _read(rel: str) -> str:
    p = ROOT / rel
    parts = [p.read_text(encoding="utf-8")]
    refs_dir = p.parent / "references"
    if p.parent.name in ("laiath", "agents") and refs_dir.is_dir():
        for ref in sorted(refs_dir.glob(f"{p.stem}-*.md")):
            parts.append(ref.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def _norm(text: str) -> str:
    """Collapse whitespace so a sentence can wrap across lines."""
    return re.sub(r"\s+", " ", text)


def _section(text: str, start: str, end: str | None = None) -> str:
    """Return the text from the first `start` marker to the next `end` marker."""
    i = text.index(start)
    j = text.index(end, i + len(start)) if end else len(text)
    return text[i:j]


# ---------------------------------------------------------------------------
# Pause policy and gap-recording guidance
# ---------------------------------------------------------------------------

PAUSE = "docs/harness/pause-rule-policy.md"
GUIDE = "docs/harness/gap-recording-guidance.md"


def test_pause_policy_is_in_the_repo_with_a_saturation_trigger() -> None:
    text = _norm(_read(PAUSE))
    assert text.startswith("--- type: reference ---")
    assert "saturation" in text.lower()
    assert "new root causes drop to zero across two consecutive evaluation cycles" in text
    assert "new root causes" in text


def test_pause_policy_covers_every_area_and_a_user_saturation_request() -> None:
    text = _norm(_read(PAUSE))
    assert "any area" in text
    assert "the user asks" in text or "the user says" in text


def test_pause_policy_names_no_claim_ledger_fields() -> None:
    forbidden = ("hook_gap", "hold_block", "guard_denied", "claim-audit-dispatcher", "events.jsonl", "decide.py", "C8_author_hold_ceiling")
    for rel in (PAUSE, GUIDE):
        text = _read(rel)
        for word in forbidden:
            assert word not in text, (rel, word)
    rows = [line for line in _read(PAUSE).splitlines() if line.startswith("|")]
    first_cells = {line.split("|")[1].strip() for line in rows}
    for sig in ("SIG-1", "SIG-2", "SIG-4", "SIG-5", "SIG-6"):
        assert sig not in first_cells, sig
    assert {"SIG-3", "SIG-7"} <= first_cells


def test_workflow_points_to_pause_policy_and_gap_guidance() -> None:
    text = _norm(_read(".laiath/workflow.md"))
    assert PAUSE in text
    assert GUIDE in text


def test_gap_guidance_names_the_canonical_gap_file_and_row_schema() -> None:
    text = _norm(_read(GUIDE))
    assert ".laiath/tasks/<task>/harness-gaps.md" in text
    for field in ("Id", "Stage", "Area", "Severity", "Instruction", "Observed", "Evidence", "Cause", "Workaround", "Proposal", "Status"):
        assert f"| {field} |" in text, field


def test_gap_guidance_keeps_frozen_facts_and_seen_again_consistent() -> None:
    text = _norm(_read(GUIDE))
    assert "Facts are never edited" in text
    assert "Append only" not in text
    # A repeat is appended as a new row, never an edit of the facts of the first row.
    assert "Seen again: HG-" in text
    assert "A repeat is appended as a new row" in text
    assert "A repeated gap is one row with a `Seen again:` list" not in text


# ---------------------------------------------------------------------------
# Questions to the user
# ---------------------------------------------------------------------------


def test_workflow_does_not_tell_main_to_ask_at_intake_or_for_the_gguf_pick() -> None:
    text = _norm(_read(".laiath/workflow.md"))
    assert "it asks the user at intake for reference repos" not in text
    assert "it asks the user which one only when" not in text


_INTAKE_FILES = (
    ".laiath/workflow.md",
    "CLAUDE.md",
    *sorted(str(p.relative_to(ROOT)) for p in (ROOT / ".claude" / "agents").rglob("*.md")),
    *sorted(str(p.relative_to(ROOT)) for p in (ROOT / ".claude" / "commands").rglob("*.md")),
    *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "docs" / "harness").glob("*.md")),
)

# "main asks for reference repos at intake" in either word order; a negated "does not ask" is allowed.
_ASK_AT_INTAKE = re.compile(
    r"(?<!not )(?<!never )\bask(?:s|ed|ing)?\b[^.;:]{0,80}\breference repos?\b[^.;:]{0,80}\bintake\b"
    r"|(?<!not )(?<!never )\bask(?:s|ed|ing)?\b[^.;:]{0,40}\bintake\b[^.;:]{0,40}\breference repos?\b",
    re.IGNORECASE,
)


def test_no_instruction_file_says_main_asks_for_reference_repos_at_intake() -> None:
    offenders = []
    for rel in _INTAKE_FILES:
        text = _norm(_read(rel))
        for m in _ASK_AT_INTAKE.finditer(text):
            offenders.append(f"{rel}: {m.group(0)}")
    assert not offenders, offenders


def test_registry_bullet_agrees_with_flow_step_1b() -> None:
    text = _norm(_read(".laiath/workflow.md"))
    bullet = _section(text, "- **Reference repos registry", "- **Pinned model GGUFs")
    assert "only when the request or prd names reference repos" in bullet
    assert "Main asks for reference repos" not in bullet
    assert "does not ask the user at intake" in text


def test_workflow_defers_questions_to_the_claude_md_rule() -> None:
    text = _norm(_read(".laiath/workflow.md"))
    assert "questions to the user are owned by CLAUDE.md" in text
    claude = _norm(_read("CLAUDE.md"))
    assert "reference repos" in claude
    assert "which GGUF" in claude


# ---------------------------------------------------------------------------
# Research flow hint
# ---------------------------------------------------------------------------


def test_research_flow_says_the_task_force_line_of_task_start_does_not_apply() -> None:
    section = _norm(_section(_read(".laiath/workflow.md"), "### Research Flow (research-only tasks)", "### General Tasks"))
    assert "REQUIRED NEXT STEP: Launch Task Force" in section
    assert "does not apply" in section


# ---------------------------------------------------------------------------
# Tool fallbacks and dispatch prompt wording
# ---------------------------------------------------------------------------


def test_claude_md_says_grep_may_be_ugrep_and_a_miss_is_not_absence() -> None:
    text = _norm(_read("CLAUDE.md"))
    assert "`grep` may be `ugrep`" in text
    assert "a miss from `grep` is not proof of absence" in text
    # The fallback commands stay named next to the note.
    assert "`git grep -n '<pattern>' -- <path>`" in text


def test_rules_reminder_dispatch_lists_conflicts_not_outcomes() -> None:
    text = _norm(_read(".claude/commands/laiath/rules-reminder.md"))
    assert "A dispatch prompt lists each conflict between sources as an item for the agent to settle" in text
    assert "never as a decided outcome" in text


# ---------------------------------------------------------------------------
# Network route, scope stage and GGUF analysis input texts
# ---------------------------------------------------------------------------

SCOPE_STAGE = "docs/harness/scope-stage.md"



def test_workflow_no_web_tool_does_not_mean_no_network_route() -> None:
    text = _norm(_read(".laiath/workflow.md"))
    bullet = _section(text, "**PDF renderer and web tools.**", "**Host check before")
    assert "no web tool does not mean no network route" in bullet
    assert "`curl` through the env proxy" in bullet


def test_scope_stage_documents_the_mark_pass_and_validator_exit() -> None:
    text = _norm(_read(SCOPE_STAGE))
    section = _section(text, "## Mark pass", "## Frozen request")
    assert "`scope/gguf-input.md`" in section
    assert "`scope_validate.py <task> --mark`" in section
    assert "exits 1" in section
    assert "expected" in section
    assert "does not run step 0" in section


def test_scope_stage_freezes_request_and_routes_later_facts_to_an_addendum() -> None:
    text = _norm(_read(SCOPE_STAGE))
    section = _section(text, "## Frozen request", "## Machine facts")
    assert "`scope/request.md` is frozen after the first scope run" in section
    assert "`scope/request-addendum.md`" in section
    assert "conclusions.assumptions" in section


def test_workflow_gguf_dispatch_lists_size_family_and_source_precedence() -> None:
    text = _norm(_read(".laiath/workflow.md"))
    assert "size family" in text
    assert "source precedence" in text
    assert "both quotes" in text


# ---------------------------------------------------------------------------
# Bring-up, target box, platform notes and device rows
# ---------------------------------------------------------------------------

CONFORMANCE = "skills/test/new-model-enable-conformance.md"
MEMORY_FORMULA = ".claude/commands/laiath/memory-formula.md"



def test_workflow_host_bring_up_has_no_llguidance_submodule_trigger() -> None:
    step0 = _norm(_section(_read(".laiath/workflow.md"), "0. Host bring-up", "1. Create or select task"))
    assert "`llguidance` submodule is not initialised" not in step0
    assert "laiath/third_party/llguidance" not in step0


def test_workflow_sudo_refusal_routes_root_steps_to_the_host_owner_not_a_password() -> None:
    step0 = _norm(_section(_read(".laiath/workflow.md"), "0. Host bring-up", "1. Create or select task"))
    assert "no agent asks for, stores or types a sudo password" in step0
    assert "one script of the root-only steps" in step0
    assert "no-sudo mode" in step0


def test_claude_md_box_rule_says_where_the_named_box_is_recorded() -> None:
    text = _norm(_read("CLAUDE.md"))
    bullet = _section(text, "**Build and GPU box.**", "**Decide against the stated target")
    assert "`scope/machine-facts.json`" in bullet
    assert "`target.exec`" in bullet



def test_conformance_skill_says_the_tier_b_script_is_windows_only_and_names_the_linux_route() -> None:
    text = _norm(_read(CONFORMANCE))
    assert "`run_conformance.sh` is Windows-only" in text
    assert "`laiath-api.exe`" in text
    assert "`LAIATH_DUMP_PROMPT_IDS`" in text
    assert "Linux route" in text


def test_memory_formula_device_rows_carry_a_pci_id_key() -> None:
    text = _norm(_read(MEMORY_FORMULA))
    table = _section(text, "### UMA Platform & BIOS Aperture Disambiguation", "The source of the number")
    assert "| PCI id |" in table
    assert "`pci_id` fact of `machine_facts.py`" in text
    assert "[name-match only]" in text
    # The contract file reads this command text; its sections stay.
    assert "## Non-interactive mode" in _read(MEMORY_FORMULA)


# ---------------------------------------------------------------------------
# Cluster: model-enablement licence step, research card
# ---------------------------------------------------------------------------

RESEARCH = ".claude/agents/research.md"





def test_workflow_me_flow_points_to_the_licence_precondition() -> None:
    step = _norm(_section(_read(".laiath/workflow.md"), "1b. Scope", "2. Design"))
    assert "weight licence" in step
    assert "ask the user only when the licence forbids the intended use" in step


def test_research_card_states_the_pre_extracted_paper_text_rule() -> None:
    text = _norm(_read(RESEARCH))
    assert "counts as read" in text
    assert "`<file>:L<line>`" in text
    assert "layout-reconstructed" in text















# ---------------------------------------------------------------------------
# Cluster: entry-file notes (scratch disk, ledger path)
# ---------------------------------------------------------------------------

ENTRY = "CLAUDE.md"


def test_entry_file_scratch_note_keeps_build_and_extract_on_local_disk() -> None:
    text = _norm(_read(ENTRY))
    assert "build and extract on the local disk" in text
    assert "mount a network or bulk volume only for large artifacts" in text
    assert "an mmap read of one GGUF" in text
    assert "`df -h <dir>` before every download" in text


def test_entry_file_ledger_path_carries_the_laiath_prefix() -> None:
    text = _read(ENTRY)
    mentions = re.findall(r"subtasks\.json", text)
    assert mentions, "the entry file no longer names the ledger file"
    prefixed = re.findall(r"\.laiath/tasks/<task>/subtasks\.json", text)
    assert len(prefixed) == len(mentions)


# ---------------------------------------------------------------------------
# Cluster: agent card pointers (mark pass, size family, weight licence)
# ---------------------------------------------------------------------------

SCOPE_CARD = ".claude/agents/scope.md"
PLAN_CARD = ".claude/agents/plan.md"


def _lines(rel: str) -> list[str]:
    return _read(rel).splitlines()


def test_scope_card_step_0_says_a_mark_pass_does_not_run_it() -> None:
    lines = [ln for ln in _lines(SCOPE_CARD) if "a mark pass does not run step 0" in ln]
    assert len(lines) == 1, lines
    # The pointer sits on the step 0 line and keeps the full-pass wording.
    assert lines[0].startswith("0. **Machine facts.**")
    assert "Runs first and is independent of steps 1-9" in lines[0]
    assert "`docs/harness/scope-stage.md`" in lines[0]


def test_plan_card_analysis_mode_points_to_size_family_and_source_precedence_without_copying_them() -> None:
    lines = _lines(PLAN_CARD)
    pointer = [ln for ln in lines if re.search(r"size family.*source precedence", ln)]
    assert len(pointer) == 1, pointer
    assert ".laiath/workflow.md" in pointer[0]
    assert not [ln for ln in lines if "GGUF metadata and tokenizer keys first" in ln]


def test_plan_card_me_skills_names_the_weight_licence_and_scope_card_does_not() -> None:
    lines = [ln for ln in _lines(PLAN_CARD) if re.search(r"weight licence", ln, re.IGNORECASE)]
    assert len(lines) == 1, lines
    assert ".laiath/workflow.md" in lines[0]
    assert not [ln for ln in _lines(SCOPE_CARD) if "licence" in ln.lower()]


# ---------------------------------------------------------------------------
# Context trim round 1 fixes: one owner per rule, no stale restatement
# ---------------------------------------------------------------------------

WORKFLOW = ".laiath/workflow.md"
AGENTS_DIR = ".claude/agents"
RULE2_AGENT_FILES = ("implement.md", "check.md", "debug.md", "kernel-design-impl.md", "plan.md")
OLD_RULE2_PHRASES = (
    "require user confirmation",
    "require user decision",
    "User picks",
    "fans these out to the user",
    "surfaces to the user",
)


def test_workflow_audit_section_keeps_the_task_force_triggers() -> None:
    text = _norm(_read(WORKFLOW))
    assert "/laiath:task-force" in text
    assert "a multi-file refactor affecting crate or module structure" in text
    assert "a user who explicitly challenges a completion claim" in text


def test_agent_files_do_not_restate_the_old_rule_2_user_confirmation() -> None:
    for name in RULE2_AGENT_FILES:
        text = _norm(_read(f"{AGENTS_DIR}/{name}"))
        for phrase in OLD_RULE2_PHRASES:
            assert phrase not in text, (name, phrase)
        assert "main decides" in text.lower(), name


def test_rule_2_defers_the_record_place_to_auto_decide_step_4() -> None:
    rule = _norm(_section(_read(WORKFLOW), "### Rule 2", "### Rule 3"))
    assert "`/laiath:auto-decide` Step 4" in rule
    assert "Revision log" not in rule


def test_access_and_waiver_rule_has_a_single_owner() -> None:
    clause = "no agent writes `accepted_by: user` on its own"
    owners = [rel for rel in (WORKFLOW, "docs/harness/host-dependencies.md") if clause in _norm(_read(rel))]
    assert owners == [WORKFLOW], owners


def test_gpu_ceiling_is_read_never_probed_by_allocation() -> None:
    """harness-test #103: an allocate-until-failure probe on a UMA box exhausted host RAM and took the CI agent down;
    on a discrete GPU the same probe pages VRAM out to system memory."""
    mf = _norm(_section(_read(".claude/commands/laiath/memory-formula.md"), "### Reading the usable ceiling"))
    assert "No agent writes or runs a program that allocates memory to find a ceiling." in mf
    assert "`python .laiath/scripts/gpu_ceiling.py --device <n>`" in mf and "instead of guessing a card" in mf and "allocates nothing" in mf
    assert "on any GPU" in mf and "Sysman free VRAM" in mf
    sc = _norm(_read(".claude/agents/scope.md"))
    assert "`python .laiath/scripts/gpu_ceiling.py --device <device.l0_index of machine-facts.json>` on the target" in sc and "no allocation probe" in sc
