#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Canon text lint: holds every tracked text file to docs/harness/claim-authoring-unified.md.

Run with:
    python3 .claude/hooks/tests/core_gates/test_claim_canon_lint.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_claim_canon_lint.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook  # noqa: E402

CANON_REL = "docs/harness/claim-authoring-unified.md"
SCHEMA_REL = ".claude/hooks/claim_schema.json"
SETTINGS_REL = ".claude/settings.json"
DISPATCHER_REL = ".claude/agents/claim-audit-dispatcher.md"
GEN_TEXT_REL = ".laiath/scripts/gen_claim_text.py"
EXCLUDED_FILES = frozenset({
    ".claude/hooks/tests/core_gates/test_claim_canon_lint.py",
    ".laiath/scripts/claim_files_migrate.py",
    ".laiath/scripts/tests/test_claim_files_migrate.py",
})


# ---- Stdlib YAML-subset parser for the fenced `canon` block ----------------

def _strip_yaml_comment(line: str) -> str:
    quote = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and quote == '"':
            escaped = True
            continue
        if ch in ('"', "'"):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
            continue
        if ch == "#" and quote is None:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    quote = None
    escaped = False
    depth = 0
    for ch in text:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\" and quote == '"':
            cur.append(ch)
            escaped = True
            continue
        if ch in ('"', "'"):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
            cur.append(ch)
            continue
        if quote is None:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(0, depth - 1)
            elif ch == sep and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_scalar_or_flow(val: str):
    val = val.strip()
    if not val:
        return ""
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar_or_flow(item) for item in _split_top_level(inner, ",")]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        out = {}
        if not inner:
            return out
        for item in _split_top_level(inner, ","):
            k, _, v = item.partition(":")
            out[_parse_scalar_or_flow(k)] = _parse_scalar_or_flow(v)
        return out
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~"):
        return None
    if re.fullmatch(r"-?[0-9]+", val):
        return int(val)
    return val


def _parse_yaml_block(lines: list[tuple[int, str]], start: int, indent: int):
    mapping: dict = {}
    i = start
    while i < len(lines):
        ind, content = lines[i]
        if ind < indent:
            break
        if ind > indent:
            raise AssertionError(f"unexpected indent in canon yaml block: {content!r}")
        if ":" not in content:
            raise AssertionError(f"expected mapping key in canon yaml block: {content!r}")
        key, _, rest = content.partition(":")
        key = str(_parse_scalar_or_flow(key.strip()))
        rest = rest.strip()
        if rest:
            mapping[key] = _parse_scalar_or_flow(rest)
            i += 1
        else:
            if i + 1 < len(lines) and lines[i + 1][0] > indent:
                sub, i = _parse_yaml_block(lines, i + 1, lines[i + 1][0])
                mapping[key] = sub
            else:
                mapping[key] = {}
                i += 1
    return mapping, i


def load_canon() -> dict:
    with open(os.path.join(REPO_ROOT, CANON_REL), encoding="utf-8") as fh:
        text = fh.read()
    m = re.search(r"```yaml\n(.*?)\n```", text, re.S)
    if not m:
        raise AssertionError(f"missing fenced yaml canon block in {CANON_REL}")
    prepared: list[tuple[int, str]] = []
    for raw in m.group(1).splitlines():
        cleaned = _strip_yaml_comment(raw)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        prepared.append((indent, cleaned.strip()))
    parsed, _ = _parse_yaml_block(prepared, 0, prepared[0][0])
    canon = parsed.get("canon")
    if not isinstance(canon, dict):
        raise AssertionError(f"top-level 'canon' mapping missing in {CANON_REL}")
    return canon


# ---- Shared helpers & denylist rules (literals built from parts) -----------

def _read_repo_file(rel: str) -> str:
    with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def _read_hook_file(name: str) -> str:
    with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as fh:
        return fh.read()


def _load_schema() -> dict:
    return json.loads(_read_hook_file("claim_schema.json"))


def _canon_author_agents() -> list[str]:
    return list(load_canon()["author_agents"])


def _denylist_rules(author_agents: list[str]) -> list[tuple[str, re.Pattern[str], bool, object]]:
    """Return [(rule_id, compiled_regex, need_claim_coword, path_predicate_or_None)]."""
    t4_targets = frozenset({
        CANON_REL,
        "CLAUDE.md",
        SCHEMA_REL,
        DISPATCHER_REL,
        *(f".claude/agents/{a}.md" for a in author_agents),
    })

    def _is_claim_hook_or_schema(p: str) -> bool:
        if p == SCHEMA_REL:
            return True
        if not p.startswith(".claude/hooks/"):
            return False
        base = p[len(".claude/hooks/"):]
        if "/" in base or not base.endswith(".py"):
            return False
        return base.startswith("claim") or base.startswith("_claim")

    raw_rules = [
        (
            "retired-top-level-claim-file",
            r"(?<![a-z0-9_-])" + "cl" + r"aims\.ya?ml\b",
            False,
            None,
        ),
        (
            "claims-agent-yaml",
            "cl" + r"aims-[a-z0-9-]+\.yaml\b",
            False,
            None,
        ),
        (
            "id-map",
            r"(?:cl" + r"aims-)?" + "id-" + r"map(?:\.json)?\b|\b" + "id-" + r"map\b",
            False,
            None,
        ),
        (
            "author_" + "no_agent",
            r"\b" + "author_" + "no_" + r"agent\b",
            False,
            None,
        ),
        (
            "no-Agent",
            r"\bno-" + "Agent" + r" author\b",
            False,
            None,
        ),
        (
            "seven",
            r"(?<![a-z])" + "sev" + r"en(?![a-z_]).{0,40}author"
            + r"|author.{0,40}(?<![a-z])" + "sev" + r"en(?![a-z])"
            + r"|_" + "sev" + r"en_(?:of_the_plan|author)",
            False,
            None,
        ),
        (
            "json-block-fallback",
            "json block " + "fallback",
            True,
            None,
        ),
        (
            "main-registers",
            r"\bmain(?: thread)? " + "regis" + r"ters (?:it|them|(?:their|its) claims)\b"
            + r"|\b" + "regis" + r"tered by (?:the )?main(?: thread)?\b",
            True,
            None,
        ),
        (
            "changed-claim-new-label",
            "changed " + r"claim.{0,40}new label",
            False,
            None,
        ),
        (
            "claims-array-alternative",
            "or name " + r"(?:it|them|each claim) in the .?cl" + r"aims.? array",
            False,
            None,
        ),
        (
            "t4-tag",
            r"\[T" + r"4\]|(?<!R2 )(?<!R2-)(?<!>= )\bT" + r"4\b(?![_-])",
            False,
            lambda p: p in t4_targets,
        ),
        (
            "c4-ceiling",
            "no audit round " + "left"
            + r"|could only end (?:in )?" + "ORPHAN" + "ED"
            + r"|can only end `?" + "ORPHAN" + r"ED\(ceiling\)"
            + r"|(?<!no )(?<!no-claim )open[- ]claim " + "ceil" + "ing"
            + r"|C4_rounds_per_owner.{0,40}life" + "time"
            + r"|life" + r"time.{0,40}C4_rounds_per_owner",
            False,
            None,
        ),
        (
            "dispatch-count-limit",
            "max_" + "dispatch|dispatch_" + r"cap(?!:\s*none\b)|open_claim_(?:cap|ceil" + r"ing)(?!:\s*none\b)"
            + r"|(?<!no )dispatch[-_ ]count (?:cap|limit)",
            False,
            None,
        ),
        (
            "claude-pointer",
            r"\b(?:step|item) [0-9]+ of the (?:CLAUDE|AGENTS)\.md\b|\bclaim bullet'?s (?:step|item) [0-9]+\b",
            False,
            None,
        ),
        (
            "claude-pointer",
            r"\b(?:CLAUDE|AGENTS)\.md\b",
            False,
            _is_claim_hook_or_schema,
        ),
        (
            "reliability-field",
            r"(?:^|[\s\"'`{,])" + "reliab" + r"ility\s*:",
            True,
            None,
        ),
        (
            "refute-path-line-ref",
            r"refut(?:e|ed)[^.\n]{0,60}<repo path>:<line>(?! form is dropped)",
            False,
            None,
        ),
        (
            "def-is-material",
            r"\bdef " + "is_mat" + r"erial\b",
            False,
            lambda p: p != ".claude/hooks/_claim_schema.py",
        ),
        (
            "main@",
            r"\bmain@(?!c\d)",
            False,
            None,
        ),
        (
            "closed-missing-refuted",
            r"PASS,\s*DEFERRED(?:,| and)\s*CORRECTED\b",
            False,
            None,
        ),
        (
            "dispositions-missing-refuted",
            r"corrected or acknowledged where that is allowed",
            False,
            None,
        ),
        (
            "decision-options-missing-refute",
            r"not one of fix-full,\s*fix-staged,\s*contain,\s*defer,\s*hold-step,\s*re-audit\b(?!,\s*refute)"
            + r"|use only those six names"
            + r"|fix-full \| fix-staged \| contain \| defer \| hold-step \| re-audit(?! \| refute)",
            False,
            None,
        ),
        (
            "research-no-write",
            r"\bno Bash,\s*no Write\b|\bIn all modes write no file\b",
            False,
            lambda p: p == ".claude/agents/research.md",
        ),
        (
            "author-card-exclusive-write",
            r"Write only under .?\.laiath/tasks/<task>/scope/(?!.*claims/scope-<slug>\.yaml)"
            + r"|the write gate allows only .?<task>/scope/\*\.json.? and .?\*\.md.?"
            + r"|you write only under .?<task>/scope/.?\."
            + r"|Write. is for this one artifact only"
            + r"|\(the one\s+file you write\)",
            False,
            lambda p: p.endswith(".md") and (
                p.startswith(".claude/agents/")
                and (p.count("/") == 2 or p.startswith(".claude/agents/references/"))
            ),
        ),
        (
            "step-gate-downstream-known",
            r"schema list .downstream_known.|.downstream_known. type\b",
            False,
            lambda p: p == ".claude/hooks/claim-step-gate.py",
        ),
        (
            "id-map-underscore",
            r"\band_the_" + "id_" + r"map_file\b",
            False,
            None,
        ),
        (
            "agents-md-exclusive-write",
            r"writes only `<task>/scope/\*\.\{json,md\}`[;,]"
            + r"|writes its own task-scoped documents only \(`<task>/plan\.md`, `<task>/design-alignment\.md`, `<task>/validation-testset\.yaml` per S-591",
            False,
            lambda p: p == "AGENTS.md",
        ),
        (
            "plan-card-research-allowlist",
            r"denies `research` writes outside `\.laiath/tasks/\*/wp/\*\.md` and `\.laiath/tasks/\*/scope/paper-notes\.md`\)",
            False,
            lambda p: p == ".claude/agents/plan.md",
        ),
        (
            "testset-ref-redteam-exclusive",
            r"writes only `<task>/testset-redteam\.md` in C-RT format",
            False,
            lambda p: p == ".claude/commands/laiath/references/validation-testset-a-gating-and-design.md",
        ),
        (
            "decisions-block-end-report",
            r"end (?:the|your) report with one fenced .?json.? block[^\n]{0,60}decisions",
            False,
            lambda p: p in (
                ".claude/agents/red-team.md",
                ".claude/agents/research.md",
                ".claude/hooks/_option_pipeline_conduct.json",
                ".claude/hooks/tests/option_pipeline/test_author_cards_decision_recording.py",
            ),
        ),
        (
            "amend-voids-open-round",
            r"an amendment (?:now )?voids (?:the|it|that) open round"
            + r"|an amendment voided its round"
            + r"|an open round of its earlier revision is void"
            + r"|test_an_open_round_warns_that_an_amendment_voids_it",
            False,
            lambda p: (
                p.startswith(".claude/agents/")
                or p in (
                    ".claude/hooks/claim_schema.json",
                    ".claude/hooks/tests/claim_audit/test_claim_state_table.py",
                    ".claude/hooks/README.md",
                )
                or p.startswith("docs/harness/")
            ),
        ),
        (
            "dispatcher-stale-ceiling-reaudit",
            r"if never audited \(no seat in any round, not .ceiling.\)|cause is not .ceiling.",
            False,
            lambda p: p == DISPATCHER_REL,
        ),
        (
            "readme-stale-step-and-ceiling",
            r"not listed in this task's plan claim files|the owner's round ceiling .C4. on opening a round",
            False,
            lambda p: p == ".claude/hooks/README.md",
        ),
        (
            "readme-stale-recursion-hierarchy",
            "any non-" + "dispatcher subagent launching anything other than",
            False,
            lambda p: p == ".claude/hooks/README.md",
        ),
        (
            "pass-gate-single-citation-channel",
            "unless the first " + r"prompt line .?claim_ids:" + r"|\bfirst line of its " + r"prompt lists a claim\b",
            False,
            lambda p: p in (".claude/hooks/README.md", ".claude/hooks/claim-pass-gate.py"),
        ),
        (
            "render-check-launch-amend-void",
            "voided by " + r"an\b",
            False,
            lambda p: p == ".claude/hooks/_claim_render.py",
        ),
        (
            "step-gate-docstring-unscoped",
            "a claim " + "gates only its own type",
            False,
            lambda p: p == ".claude/hooks/_claim_step.py",
        ),
        (
            "f10-only-pass-allows",
            r"claim\(s\) that are " + r"not PASS\b|only a PASS claim, " + r"not superseded|only a PASS claim " + r"allows the dispatch|are not " + r"PASS: let the audit finish",
            False,
            lambda p: p in (".claude/hooks/_claim_step.py", ".claude/hooks/tests/claim_audit/test_ca2_step_gate.py"),
        ),
        (
            "model-amend-voids-open-round",
            "The open round, " + "if any, is voided|" + r"Allowed for every claim that is not closed \(REGISTERED, PENDING",
            False,
            lambda p: p == ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py",
        ),
        (
            "funnel-amend-nonexistent",
            "claim_funnel\\.py " + r"amend\b",
            False,
            lambda p: p == "docs/harness/claim-audit-hook-gate-mechanism.md",
        ),
        (
            "option-scout-writes-record",
            "the agent or " + r"`?option-scout`? \(agent-owned\)",
            False,
            lambda p: p == "docs/harness/modules/option-pipeline-v2-state-and-decisions.md",
        ),
        (
            "step-comment-other-held-by-blocker",
            "is held only " + "by a blocker",
            False,
            lambda p: p == ".claude/hooks/_claim_step.py",
        ),
        # Round-6 text-audit regression guards (register gate bash claim path guidance)
        (
            "register-gate-claims-slug-omit-agent",
            r"<task>/claims/" + r"<slug>\.yaml",
            False,
            lambda p: p == ".claude/hooks/claim-author-register-gate.py",
        ),
        (
            "telemetry-audit-gen-claim-text-hooks-path",
            r"\.claude/hooks/" + r"gen_claim_text\.py",
            False,
            lambda p: p == ".claude/commands/laiath/telemetry-audit.md",
        ),
        (
            "telemetry-forensics-stale-hook-errors-path",
            r"\.laiath/" + r"hook-errors\.jsonl",
            False,
            lambda p: p == "skills/governance/telemetry-forensics/SKILL.md",
        ),
        (
            "telemetry-forensics-stale-events-ndjson-path",
            r"\.laiath/" + r"events\.ndjson",
            False,
            lambda p: p == "skills/governance/telemetry-forensics/SKILL.md",
        ),
        (
            "stop-auto-decide-stale-grade2-only",
            "closes a grade 2 FAIL as " + "CORRECTED, main decides",
            False,
            lambda p: p == ".claude/hooks/_claim_stop.py",
        ),
        (
            "funnel-s3-c1-counts-stale",
            "rows C1 " + "counts",
            False,
            lambda p: p == ".laiath/scripts/claim_funnel.py",
        ),
        (
            "funnel-s3-hand-causes-partial",
            "with cause `c1` or " + "`t4`",
            False,
            lambda p: p == ".laiath/scripts/claim_funnel.py",
        ),
        (
            "totality-exceeds-c1-counted-blocks",
            "exceeds C1 " + "counted blocks",
            False,
            lambda p: p == ".claude/hooks/tests/claim_audit/test_claim_author_totality.py",
        ),
        (
            "hold-hook-c1-fourth-stop",
            "C1 would release " + "the fourth stop",
            False,
            lambda p: p == ".claude/hooks/tests/claim_audit/test_claim_author_hold_hook.py",
        ),
        (
            "fold-hand-causes-incomplete",
            "with cause " + "`c1`, `t4` or `ceiling`",
            False,
            lambda p: p == ".claude/hooks/_claim_fold.py",
        ),
        (
            "fold-free-block-c1-unmarked",
            "kind that " + "C1 does not count",
            False,
            lambda p: p == ".claude/hooks/_claim_fold.py",
        ),
        # Artifact inventory regression guard
        (
            "mech-artifact-inventory-a17-stale",
            "A1-" + "A17",
            False,
            lambda p: p == "docs/harness/claim-audit-hook-gate-mechanism.md",
        ),
        # Main-Stop fallback cap regression guard
        (
            "canon-handback-stop-cap-8500-stale",
            "Stop: " + "8500|8,500 on UserPromptSubmit " + "and the Stop fallback",
            False,
            lambda p: p == CANON_REL,
        ),
        # Stale-wording guards. An amend never voids the open round (a PENDING claim's amend is refused `amend_pending`;
        # only `withdraw` voids it, and that sentence stays), `claim_funnel.py` has no `amend` subcommand, and a supersede target may
        # not be described as "only a PASS claim allows".
        (
            "canon-amend-voids-open-round-stale",
            r"\bamend[^.\n]{0,80}open round is voided|open round is voided[^.\n]{0,80}\bamend",
            False,
            lambda p: p == CANON_REL,
        ),
        (
            "claim-funnel-amend-subcommand-stale",
            r"claim_funnel\.py amend\b",
            False,
            None,
        ),
        (
            "only-a-pass-claim-allows-stale",
            r"only a PASS claim allows",
            False,
            None,
        ),
        # PR red-team, scope-stage, author-tool, and C4 debt guards
        (
            "redteam-pr-mode-omits-claims-yaml",
            r"Write ONLY `<task>/report-redteam\.md`" + r"(?! \(and `<task>/claims/red-team-<slug>\.yaml`)",
            False,
            lambda p: p == ".claude/agents/red-team.md",
        ),
        (
            "scope-stage-research-no-write-sonnet",
            "research` has no " + "Write/Bash and runs as sonnet",
            False,
            lambda p: p == "docs/harness/scope-stage.md",
        ),
        (
            "stop-register-loop-no-agent-tool",
            "author with no " + "Agent tool",
            False,
            lambda p: p == ".claude/hooks/_claim_stop.py",
        ),
        (
            "route-b-test-name-no-agent-tool",
            "kernel_design_impl_has_no_" + "agent_tool",
            False,
            lambda p: p == ".claude/hooks/tests/claim_audit/test_claim_route_b_offline.py",
        ),
        (
            "ref-model-v16-no-agent-tool",
            r"`author_stop\(names=\.\.\.\)`: no " + "Agent tool",
            False,
            lambda p: p == ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py",
        ),
        (
            "render-round-cause-c4-stale",
            "audit rounds \\(C4_" + "rounds_per_owner\\)|an owner PASS or a never-audited hand-off " + "returns rounds|a later PASS " + "lowers it",
            False,
            lambda p: p in (".claude/hooks/_claim_render.py", ".claude/hooks/tests/claim_audit/test_claim_p1_gate_semantics.py"),
        ),
    ]
    return [(rid, re.compile(pat, re.IGNORECASE), cw, pred) for rid, pat, cw, pred in raw_rules]


def _match_lines(relpath: str, lines: list[str], rules: list[tuple[str, re.Pattern[str], bool, object]]) -> list[tuple[int, str]]:
    """Return [(1-based line_no, rule_id)] matched by the denylist on `lines`."""
    hits: list[tuple[int, str]] = []
    applicable = [(rid, rx, cw) for rid, rx, cw, pred in rules if pred is None or pred(relpath)]
    if not applicable:
        return hits
    n = len(lines)
    for i, line in enumerate(lines):
        win = None
        for rid, rx, cw in applicable:
            if rx.search(line):
                if cw:
                    if win is None:
                        win = "\n".join(lines[max(0, i - 1):min(n, i + 2)]).lower()
                    if "claim" not in win:
                        continue
                hits.append((i + 1, rid))
    return hits


# ---- Table data: baseline must-hit and must-not-hit rows ----

# Verbatim baseline text (cited line plus neighbour lines; no git access at test runtime).
# Tuple: (repo_path, cited_1based_line, start_1based_line, expected_rule, category_label, lines)
MUST_HIT_BASE_ROWS: tuple[tuple[str, int, int, str, str, tuple[str, ...]], ...] = (
    (
        ".claude/hooks/claim-author-register-gate.py", 3, 2, "sev" + "en", "register-gate",
        (
            "# -*- coding: utf-8 -*-",
            '"""SubagentStop hook (matcher: the sev' + 'en author agents of `author_agents` in claim_schema.json: red-team, check, kernel-design-impl, plan, debug,',
            "kernel-perf-optimization, profiling): the author registers its own claims (registered in `.claude/settings.json`).",
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 120, 119, "main-registers", "register-gate",
        (
            '_NAME_IN_RETURN = ("if the dispatcher call returns and no claim was registered, do not repeat it: name each claim in the `claims` array of the "',
            '                   "return block and the main thread registers ' + 'it.")',
            "REASON = _msg(",
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 143, 142, "main-registers", "register-gate",
        (
            '        "and this hook could not register the claim entries of your dispatcher calls or claims.yaml for you.",',
            '        "name each claim in the `claims` array of the return block (its claim text or its label); the main thread registers ' + 'it.",',
            '        detail, stop="do not repeat the dispatcher call.")',
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 318, 317, "main-registers", "register-gate",
        (
            "    directory, else the current task's, else None), so the hook registers them itself and no deny has to reach the subagent; else `block` with",
            "    REASON_UNINTERCEPTED and the problem (the return block names the claims, main registers " + "them). The dispatcher calls go through `_per_stop`",
            "    (review v2 FINDINGS 1 and 3): supersede and the per-entry rules apply, a `register` always registers at least one entry (dry run), and a",
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 27, 26, "id-map", "register-gate",
        (
            "transcript shows (`_claim_register.yaml_entries`), declares the claims for the author itself in one ledger transaction, writes",
            "`claims-id-map.json` (label to hook-assigned id, and the hook-built dispatch prompt) next to the claims file (else in the current task) and",
            "blocks the stop once with the id map and that dispatch prompt (the fenced id array plus the `CLAIM-BLOCKS:` line of the hook-written block",
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 669, 668, "id-map", "register-gate",
        (
            "    `(reason, problems)`: the block reason with the id map and the hook-built dispatch prompt(s) (the one text the author needs for the second",
            "    dispatch), or None and the problems of a refused file (nothing is written then). The map file `claims-id-map.json` holds the same prompts",
            "    (`dispatch_prompt`: the first; `dispatch_prompts`: all, one per call). Issue 33 change 3A: the entries are filtered inside the transaction",
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 444, 443, "changed-claim-new-label", "inline-file-back",
        (
            '            clashes.append(f"entry {k} ({label or e.get(\'claim_id\')}): names the claim {e.get(\'claim_id\')} by claim_id; this hook registers new "',
            '                           "claims only, so the amendment was not applied (send a changed claim under a new label, or name it in the `claims` array)")',
            "            continue",
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 455, 454, "changed-claim-new-label", "inline-file-back",
        (
            '            clashes.append(f"entry {k} ({label}): the label already names your claim {by_label[label]} with other content; this hook "',
            '                           "registers new claims only, so give a changed claim a new label")',
            "            continue",
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 444, 443, "claims-array-alternative", "inline-file-back",
        (
            '            clashes.append(f"entry {k} ({label or e.get(\'claim_id\')}): names the claim {e.get(\'claim_id\')} by claim_id; this hook registers new "',
            '                           "claims only, so the amendment was not applied (send a changed claim under a new label, or name it in the `claims` array)")',
            "            continue",
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 750, 749, "claims-array-alternative", "inline-file-back",
        (
            '                   + " | ".join(dropped) + "; fix only those and send them in a new dispatcher call: this hook registers the new entries "',
            '                   "at your next stop (or name them in the `claims` array of your return block).")',
            '    srcs = SOURCE_TEXT.get(source, SOURCE_TEXT["yaml"])',
        ),
    ),
    (
        ".claude/hooks/claim-author-register-gate.py", 753, 752, "claude-pointer", "inline-file-back",
        (
            '    return _msg("claims-registered", f"the claim entries of {srcs} were registered by this hook, because your dispatcher call went out without registering them and issued you no id.",',
            '                nxt, det, stop="do not register the claims again; send the dispatch prompt once (step 5 of the CLAUDE.md claim bullet: the second call, not a repeat).", payload=body), []',
            "",
        ),
    ),
    # (5 claude-pointer rows include above + 4 below)
    (
        ".claude/hooks/claim_schema.json", 51, 50, "claude-pointer", "agent-types",
        (
            '    "author-waiting-no-child": ["status waiting needs a child of yours that is not an audit agent (background work of this stop or a recorded launch), and none is recorded.", "report done or blocked with an artifact, or launch the work you wait for before you stop."],',
            '    "author-round-open": ["an audit round of your own claim is open, a reviewer was launched for it, and no reviewer has finished it after the hook waited {const:in_hook_wait_s} seconds.", "end your turn now, without sleeping and without a further dispatch for this round (step 5 of the CLAUDE.md claim bullet was made). You cannot see when the round ends; the hook checks it at each of your stops and waits for it. Every block counts against the {const:C8_author_hold_ceiling} blocks of your stops; after {const:C8_author_hold_ceiling} of them the claim goes to the main thread as released unverified (that is the designed outcome of a slow round, not an error of yours)."],',
            '    "author-round-idle": ["an audit round of your own claim is open, but no reviewer was launched for it and no child of yours is still running, so no reviewer is running and nothing will finish the round; the hook did not wait.", "do not sleep: send the claim bullet\'s step 5 call (claim-audit-dispatcher, once) with exactly the dispatch prompt of your registration reply (the id array, one empty line, the CLAIM-BLOCKS line), sent unchanged, then stop again; amend the claim first if its evidence changed. Every block counts against the {const:C8_author_hold_ceiling} blocks of your stops."],',
        ),
    ),
    (
        ".claude/hooks/claim_schema.json", 52, 51, "claude-pointer", "agent-types",
        (
            '    "author-round-open": ["an audit round of your own claim is open, a reviewer was launched for it, and no reviewer has finished it after the hook waited {const:in_hook_wait_s} seconds.", "end your turn now, without sleeping and without a further dispatch for this round (step 5 of the CLAUDE.md claim bullet was made). You cannot see when the round ends; the hook checks it at each of your stops and waits for it. Every block counts against the {const:C8_author_hold_ceiling} blocks of your stops; after {const:C8_author_hold_ceiling} of them the claim goes to the main thread as released unverified (that is the designed outcome of a slow round, not an error of yours)."],',
            '    "author-round-idle": ["an audit round of your own claim is open, but no reviewer was launched for it and no child of yours is still running, so no reviewer is running and nothing will finish the round; the hook did not wait.", "do not sleep: send the claim bullet\'s step 5 call (claim-audit-dispatcher, once) with exactly the dispatch prompt of your registration reply (the id array, one empty line, the CLAIM-BLOCKS line), sent unchanged, then stop again; amend the claim first if its evidence changed. Every block counts against the {const:C8_author_hold_ceiling} blocks of your stops."],',
            '    "author-no-claim": ["you stop with no claim registered in this task, and a claim is mandatory: when nothing in your work needs a claim, that statement is itself the claim to register.", "register a claim with claim-audit-dispatcher, then stop again. If you already called the dispatcher and no claim was registered (the registration step did not run for your call, and calling it again cannot change that), or you have no Agent tool, do not call it again: name each claim in the claims array of the final json block, so that the main thread registers ' + 'them, then stop again. After {const:C8_author_hold_ceiling} blocks of your stops the stop is released unverified and handed to the main thread."]',
        ),
    ),
    (
        ".claude/hooks/tests/fixtures/claim_audit/replay/hold-round-open-free.json", 6, 5, "claude-pointer", "agent-types",
        (
            '  "kind": "author-round-open",',
            '  "reason": "claim-author-hold: blocked (author-round-open) — an audit round of your own claim is open, a reviewer was launched for it, and no reviewer has finished it after the hook waited 90 seconds.\\nNEXT: end your turn now, without sleeping and without a further dispatch for this round (step 5 of the CLAUDE.md claim bullet was made). You cannot see when the round ends; the hook checks it at each of your stops and waits for it.\\nSTOP: a blocked stop is not repeated unchanged; do what NEXT says, or report the blocked work.\\nDETAIL: Every block counts against the 5 blocks of your stops; after 5 of them the claim goes to the main thread as released unverified (that is the designed outcome of a slow round, not an error of yours).",',
            '  "rows": [',
        ),
    ),
    (
        ".claude/hooks/tests/fixtures/claim_audit/replay/hold-wait-ended-after-expiry.json", 5, 4, "claude-pointer", "agent-types",
        (
            '  "kind": "author-round-idle",',
            '  "reason": "claim-author-hold: blocked (author-round-idle) — an audit round of your own claim is open, but no reviewer was launched for it and no child of yours is still running, so no reviewer is running and nothing will finish the round; the hook did not wait.\\nNEXT: do not sleep: send the claim bullet\'s step 5 call (claim-audit-dispatcher, once) with exactly the dispatch prompt of your registration reply (the id array, one empty line, the CLAIM-BLOCKS line), sent unchanged, then stop again; amend the claim first if its evidence changed. Every block counts against the 5 blocks of your stops.\\nSTOP: a blocked stop is not repeated unchanged; do what NEXT says, or report the blocked work.",',
            '  "free": false,',
        ),
    ),
    # 
    (
        ".claude/hooks/_claim_author.py", 509, 508, "main-registers", "author-hold",
        (
            "    `hook_gap combo_unproved`). Calling the dispatcher again cannot register anything then: such an author takes the return-block path of an author",
            "    with no Agent tool (its `claims` array, registered by main). Two cases are no unintercepted launch: a launch whose call the step gate denied is no",
            "    launch (`denied_launches`), and an owner with a refusal row of the dispatch gate (`C2_COUNTED`: `reg_denied`, `launch_denied`, `lineage_cap`) was",
        ),
    ),
    (
        ".claude/hooks/_claim_author.py", 525, 524, "main-registers", "author-hold",
        (
            "    (`author_" + "no_agent` of the schema) cannot call the dispatcher: it names its claims in the `claims` array of its final return block and",
            "    the MAIN thread registers " + "them (DR-F15). When main has registered every named claim since the hold opened (an older claim of main, or one",
            "    already decided, does not count) the hold closes. Otherwise the stop is handed to main at once (R1-rework-1): main is not running while the",
        ),
    ),
    (
        ".claude/hooks/claim-author-hold.py", 9, 8, "main-registers", "author-hold",
        (
            "releases the stop unverified and hands the claim to the main thread (`author_released_unverified`, `handed_to_main`). An author with",
            "no Agent tool names its claims in the return and the main thread registers " + "them (DR-F15). The decision is `_claim_author.author_decision` (pure, shared with `claim_funnel.py replay`); this file",
            "is the shell: stdin, the kill switch, the report (through `_handback.report_text` only), the in-hook wait for an open round",
        ),
    ),
    (
        ".claude/hooks/_claim_fold.py", 145, 144, "no-Agent", "fold-states",
        (
            "    closed_from_ts: float = 0           # `last_ts` as it stood when an author's `corrected` disposition closed the claim: a restated ref is checked against it (R1-ca3-5)",
            "    declared_at: float = 0              # the time of the `declared` row (never moves; `last_ts` does): the no-" + "Agent author hold reads it (R1-ca3-3)",
            "    lineage_len: int = 0",
        ),
    ),
    (
        ".claude/hooks/claim_schema.json", 53, 52, "main-registers", "schema",
        (
            '    "author-round-idle": ["an audit round of your own claim is open, but no reviewer was launched for it and no child of yours is still running, so no reviewer is running and nothing will finish the round; the hook did not wait.", "do not sleep: send the claim bullet\'s step 5 call (claim-audit-dispatcher, once) with exactly the dispatch prompt of your registration reply (the id array, one empty line, the CLAIM-BLOCKS line), sent unchanged, then stop again; amend the claim first if its evidence changed. Every block counts against the {const:C8_author_hold_ceiling} blocks of your stops."],',
            '    "author-no-claim": ["you stop with no claim registered in this task, and a claim is mandatory: when nothing in your work needs a claim, that statement is itself the claim to register.", "register a claim with claim-audit-dispatcher, then stop again. If you already called the dispatcher and no claim was registered (the registration step did not run for your call, and calling it again cannot change that), or you have no Agent tool, do not call it again: name each claim in the claims array of the final json block, so that the main thread registers ' + 'them, then stop again. After {const:C8_author_hold_ceiling} blocks of your stops the stop is released unverified and handed to the main thread."]',
            "  },",
        ),
    ),
    (
        ".claude/hooks/tests/fixtures/claim_audit/replay/hold-h01-no-claim.json", 5, 4, "main-registers", "funnel",
        (
            '  "kind": "author-no-claim",',
            '  "reason": "claim-author-hold: blocked (author-no-claim) — you stop with no claim registered in this task, and a claim is mandatory: when nothing in your work needs a claim, that statement is itself the claim to register.\\nNEXT: register a claim with claim-audit-dispatcher, then stop again.\\nSTOP: a blocked stop is not repeated unchanged; do what NEXT says, or report the blocked work.\\nDETAIL: If you already called the dispatcher and no claim was registered (the registration step did not run for your call, and calling it again cannot change that), or you have no Agent tool, do not call it again: name each claim in the claims array of the final json block, so that the main thread registers ' + 'them, then stop again. After 5 blocks of your stops the stop is released\\nDETAIL: unverified and handed to the main thread.",',
            '  "free": false,',
        ),
    ),
    # cards
    (
        ".claude/agents/plan.md", 386, 385, "main-registers", "dispatcher",
        (
            "(its dispatch prompt, sent unchanged: the id array and one `CLAIM-BLOCKS:` line naming the hook-written block files; the CLAUDE.md Claim Audit Verification bullet owns the protocol), at most 3 ids per call, and end the turn after the second call returns.",
            "If the reply says the claims could not be registered, do not repeat the call: name each claim in the `claims` array of your final json block and the main thread registers " + "it. After dispatching `claim-audit-dispatcher`, do not sleep or poll: the result arrives as a notification, so end the turn.",
            "",
        ),
    ),
    (
        ".claude/agents/red-team.md", 182, 181, "main-registers", "dispatcher",
        (
            "dispatch again with the JSON id array and the claim blocks from that reply (its dispatch prompt, sent unchanged: the id array and one `CLAIM-BLOCKS:` line naming the hook-written block files; the CLAUDE.md Claim Audit Verification bullet owns the protocol), at most 3 ids per call, and end the turn after the second call returns.",
            "If the reply says the claims could not be registered, do not repeat the call: name each claim in the `claims` array of your final json block and the main thread registers " + "it. After dispatching `claim-audit-dispatcher`, do not sleep or poll: the result arrives as a notification, so end the turn.",
            "`claims: []` is invalid for every task: with no design claim, write ONE claim entry that states what you checked and why no further design claim is needed, and register it. The `claim-author-hold` hook reads the end of your final report.",
        ),
    ),
    (
        ".claude/agents/check.md", 314, 313, "main-registers", "dispatcher",
        (
            "dispatch again with the JSON id array and the claim blocks from that reply (its dispatch prompt, sent unchanged: the id array and one `CLAIM-BLOCKS:` line naming the hook-written block files; the CLAUDE.md Claim Audit Verification bullet owns the protocol), at most 3 ids per call, and end the turn after the second call returns.",
            "If the reply says the claims could not be registered, do not repeat the call: name each claim in the `claims` array of your final json block and the main thread registers " + "it.",
            "Closed entry rules (`docs/harness/claim-entry-example.md`): `label` is a short descriptive slug (never `c<digits>`),",
        ),
    ),
    (
        ".claude/agents/debug.md", 543, 542, "main-registers", "dispatcher",
        (
            "dispatch again with the JSON id array and the claim blocks from that reply (its dispatch prompt, sent unchanged: the id array and one `CLAIM-BLOCKS:` line naming the hook-written block files; the CLAUDE.md Claim Audit Verification bullet owns the protocol), at most 3 ids per call, and end the turn after the second call returns.",
            "If the reply says the claims could not be registered, do not repeat the call: name each claim in the `claims` array of your final json block and the main thread registers " + "it.",
            "Closed entry & required-reads rules (`docs/harness/claim-entry-example.md`): `label` is a short descriptive slug (never `c<digits>`),",
        ),
    ),
    # cards
    (
        ".claude/agents/kernel-design-impl.md", 275, 274, "main-registers", "author-cards",
        (
            "dispatch again with the JSON id array and the claim blocks from that reply (its dispatch prompt, sent unchanged: the id array and one `CLAIM-BLOCKS:` line naming the hook-written block files; the CLAUDE.md Claim Audit Verification bullet owns the protocol), at most 3 ids per call, and end the turn after the second call returns.",
            "If the reply says the claims could not be registered, do not repeat the call: name each claim in the `claims` array of your final json block and the main thread registers " + "it.",
            "Closed entry rules (`docs/harness/claim-entry-example.md`): `label` is a short descriptive slug (never `c<digits>`), `claim_kind` MUST be `root_cause | design_premise | verification_result | other` (never `code_fact` or `api_contract`),",
        ),
    ),
    (
        ".claude/agents/kernel-perf-optimization.md", 223, 222, "main-registers", "author-cards",
        (
            "dispatch again with the JSON id array and the claim blocks from that reply (its dispatch prompt, sent unchanged: the id array and one `CLAIM-BLOCKS:` line naming the hook-written block files; the CLAUDE.md Claim Audit Verification bullet owns the protocol), at most 3 ids per call, and end the turn after the second call returns.",
            "If the reply says the claims could not be registered, do not repeat the call: name each claim in the `claims` array of your final json block and the main thread registers " + "it.",
            "Closed entry rules: `label` is a short slug (never `c<digits>`), `claim_kind` is `root_cause | design_premise | verification_result | other`, `criticality` is `critical | routine`, `cmd:` uses portable repo-relative commands, a revised entry replacing a `PASS` claim sets `supersedes: \"<old-claim-id>\"` + `reason_pass_wrong`,",
        ),
    ),
    (
        ".claude/agents/profiling.md", 122, 121, "main-registers", "author-cards",
        (
            "dispatch again with the JSON id array and the claim blocks from that reply (its dispatch prompt, sent unchanged: the id array and one `CLAIM-BLOCKS:` line naming the hook-written block files; the CLAUDE.md Claim Audit Verification bullet owns the protocol), at most 3 ids per call, and end the turn after the second call returns.",
            "If the reply says the claims could not be registered, do not repeat the call: name each claim in the `claims` array of your final json block and the main thread registers " + "it.",
            "Closed entry rules: `label` is a short slug (never `c<digits>`), `claim_kind` is `root_cause | design_premise | verification_result | other`, `criticality` is `critical | routine`, `cmd:` uses portable repo-relative commands, a revised entry replacing a `PASS` claim sets `supersedes: \"<old-claim-id>\"` + `reason_pass_wrong`,",
        ),
    ),
    # CLAUDE.md and README.md
    (
        "CLAUDE.md", 24, 23, "sev" + "en", "claude-md",
        (
            "- **Claim Audit Verification & Escalation (Mandatory before Implement).** Claim scope (this bullet is its one owner; every other text points here): every technical task (FE/ME/BF/PO) must register at least one claim before Implement, and every author agent registers at least one claim",
            "  (the sev" + "en `author_agents` in `.claude/hooks/claim_schema.json`: `red-team`, `check`, `kernel-design-impl`, `plan`, `debug`, `kernel-perf-optimization`, `profiling`); leave >= 1 confirmed claim in `.laiath/.claim-ledger/`:",
            "  1. Plans formulate atomic claims in `<task>/claims.yaml` (`plan`-exclusive and append-only across multi-pass `plan` spawns — main and other authors never overwrite `<task>/claims.yaml`;",
        ),
    ),
    (
        "CLAUDE.md", 34, 33, "sev" + "en", "claude-md",
        (
            "    The dispatcher is the sole agent permitted to launch `claim-reviewer` seats (`main` and other subagents never call `claim-reviewer` directly).",
            "  6. An author agent makes steps 3-5 itself: any of the sev" + "en in `author_agents` of `.claude/hooks/claim_schema.json` (`red-team`, `check`, `kernel-design-impl`, `plan`, `debug`, `kernel-perf-optimization`, `profiling`); the `claim-author-register-gate` hook blocks its stop otherwise (`author-no-claim` when it registered none).",
            "    The author only registers: the independent dispatcher and its reviewers run the audit, never the author.",
        ),
    ),
    (
        "CLAUDE.md", 37, 36, "main-registers", "claude-md",
        (
            "  7. An author that wrote `<task>/claims.yaml` and made no call: its stop registers the claims from the file and replies with the dispatch prompt; send it once (step 5), name the claim ids in the `claims` array of the final json block and end the turn.",
            "  8. When the call was not intercepted and the stop hook did not register the claims either (gate reason `dispatch-unintercepted`): do not repeat the call; name each claim in the `claims` array of the final json block and the main thread registers " + "it.",
            "     When `<task>/claims-id-map.json` already exists (the stop hook registered the entries into `REGISTERED`), main dispatches its `dispatch_prompts` immediately in the next `claim-audit-dispatcher` call (step 5) before unrelated stage transitions, instead of re-sending full `claims.yaml` entries (`not_registered` / `no_eligible`).",
        ),
    ),
    (
        ".claude/hooks/README.md", 43, 42, "main-registers", "claude-md",
        (
            "| `claim-dispatch-gate.py` | PreToolUse Agent/Task/Skill | claim audit |",
            "| `claim-author-hold.py` | SubagentStop author agents | an author with no Agent tool names its claims in the return and main registers " + "them |",
            "| `claim-author-register-gate.py` | SubagentStop | `author_" + "no_agent` |",
        ),
    ),
    (
        ".claude/hooks/README.md", 44, 43, "id-map", "claude-md",
        (
            "| `claim-author-hold.py` | SubagentStop |",
            "| `claim-author-register-gate.py` | SubagentStop author agents | stamps `claim_id` + merges `<task>/claims-id-map.json`; `author_" + "no_agent` is `[]` |",
            "| `audit-recursion-guard.py` | PreToolUse |",
        ),
    ),
    # tests
    (
        ".claude/hooks/tests/claim_audit/test_claim_author_decision.py", 182, 181, "sev" + "en", "readme",
        (
            "",
            "    def test_the_author_agents_of_the_schema_are_the_sev" + "en_of_the_plan_and_no_audit_agent_is_one(self):",
            "        sch = S.schema()",
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_ca3_author_hold.py", 65, 64, "sev" + "en", "readme",
        (
            "    def test_author_no_claim_return_blocked(self):",
            '        """G14, G43: every one of the sev' + 'en author agents, with no claim of its own, is blocked (no allow in silence), and the hold row says so."""',
            '        for agent in S.schema()["author_agents"]:',
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_ca3_author_hold.py", 259, 258, "main-registers", "readme",
        (
            "    through unenforced, `hook_gap combo_unproved subagent:Agent`) cannot register by calling again. After that launch its stop takes the return-block",
            '    path of an author with no Agent tool: it names its claims in the `claims` array and main registers ' + 'them."""',
            "",
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_ca3_author_hold.py", 317, 316, "main-registers", "readme",
        (
            '    """N10, DR-F15: `kernel-design-impl`, `kernel-perf-optimization` and `profiling` cannot call the dispatcher. They name their claims in the',
            '    `claims` array of the final return block (by the text, label or id under which main registers ' + 'them) and the main thread registers ' + 'them."""',
            "",
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_ca3_author_hold.py", 343, 342, "main-registers", "readme",
        (
            "                self.run_agent(agent)",
            "            # main registers " + "it (after the hold opened) by the text of the claim, or by its id, with the same result",
            '            for key, kw in (("the kernel is race free", {"text": "The  kernel is RACE free"}), ("m7", {})):',
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_ca3_author_hold.py", 267, 266, "no-Agent", "readme",
        (
            '        led = self.launched("claim-audit-dispatcher")',
            '        res, specs = decide(led, report, agent="plan")                     # like a no-' + 'Agent author: handed to main at once (R1-rework-1)',
            '        self.assertEqual((res["decision"], res["cause"], kinds(specs)), ("handed", "needs-main", ["hold_opened_author", "handed_to_main"]))',
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_ca3_author_hold.py", 373, 372, "no-Agent", "readme",
        (
            '    def held(self, agent="profiling", at=T0 + 100, session=SESSION):',
            '        """A ledger in which the hold of a no-' + 'Agent author has opened at `at`: its first stop had no return block (`author-grammar`), so',
            '        the hold stays live and the next stop reads the claims array."""',
        ),
    ),
    # tests
    (
        ".claude/hooks/tests/claim_audit/test_ca1_registration.py", 445, 444, "sev" + "en", "docs",
        (
            "",
            "    def test_r1_ca1_8_texts_name_the_sev" + "en_authors(self):",
            '        """R1-ca1-8: the hook docstring and the claim-audit paragraph of the child CLAUDE.md name every author agent of `author_agents` (sev' + 'en), and',
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_ca1_registration.py", 446, 445, "sev" + "en", "docs",
        (
            "    def test_r1_ca1_8_texts_name_the_sev" + "en_authors(self):",
            '        """R1-ca1-8: the hook docstring and the claim-audit paragraph of the child CLAUDE.md name every author agent of `author_agents` (sev' + 'en), and',
            '        the paragraph no longer says that only the `plan` or `red-team` author makes the dispatcher call."""',
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_handback_verdict_and_register_hold.py", 541, 540, "sev" + "en", "docs",
        (
            "",
            "    def test_all_sev" + "en_author_cards_carry_closed_enums_supersedes_and_isolated_claims_yaml_rules(self):",
            "        author_cards = (",
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_claim_author_register_gate.py", 4, 3, "sev" + "en", "docs",
        (
            '"""',
            "claim-author-register-gate.py as the harness runs it (`python -I -S`, SubagentStop payload on stdin): an author agent (any of the sev" + "en",
            "in `author_agents`, e.g. plan or red-team) that wrote a claims.yaml with a claim and registered none is blocked once; an author that registered, wrote no claims, was",
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_claim_registration_replay.py", 158, 157, "main-registers", "docs",
        (
            "    def test_every_author_card_says_what_the_claims_array_names(self):",
            '        """With an Agent tool the author names the hook-assigned ids it registered; without one it names each claim by text, label or id and main registers ' + 'it."""',
            "        for name in AUTHOR_CARDS:",
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_handback_verdict_and_register_hold.py", 474, 473, "id-map", "docs",
        (
            '                fh.write("# store\\n" * 20)',
            "            # Pre-existing id-map entry from another author must be preserved (merged, never clobbered)",
            '            id_map_path = os.path.join(root, task_rel, "claims-id-map.json")',
        ),
    ),
    # 
    (
        ".claude/hooks/tests/claim_audit/test_claim_main_reaudit.py", 15, 14, "id-map", "step-gate",
        (
            "    and the step-hold text no longer offers a by-id dispatch for states where it is refused.",
            "  * The deny texts `no_eligible`, `duplicate` and `entry` name the state tool, the id-map file and the dispatcher card state table;",
            "    the duplicate reply names the matching claim id and state.",
        ),
    ),
    (
        ".claude/hooks/tests/claim_audit/test_claim_gate_yaml_path.py", 14, 13, "no-Agent", "option-pipeline",
        (
            "  * (e) a bare or fenced json array wins over a `CLAIMS-YAML:` line;",
            "  * (f) a no-" + "Agent author whose return names label `cache-bounded` is released `registered-by-main` after (a);",
            "  * the dispatcher prompt that names a YAML path is denied by none of the hooks that match an `Agent` call;",
        ),
    ),
    (
        ".claude/hooks/tests/option_pipeline/test_option_pipeline_agents_commands.py", 206, 205, "main-registers", "option-pipeline",
        (
            '                "json block whose `claims` array names each claim by the text, label or id under which the main thread "',
            '                "registers ' + 'it; the main thread registers ' + 'them with claim-audit-dispatcher, and your stop stays held until it has, "',
            '                "for at most 5 stop attempts (`C8_author_hold_ceiling` in `claim_schema.json`).")   # the C8 ceiling is named',
        ),
    ),
    (
        ".claude/hooks/tests/option_pipeline/test_author_cards_decision_recording.py", 15, 14, "sev" + "en", "author-cards",
        (
            "",
            "The author cards are the sev" + "en agents of `author_agents` in the claim schema, so the list below is checked against it.",
            "",
        ),
    ),
    # Additional base checks (t4-tag, c4-ceiling)
    (
        "CLAUDE.md", 28, 27, "t4-tag", "claude-md",
        (
            "  2. Claims:",
            "  3. Registration & single-call dispatch (`[T4]`): write at most 3 claim entries per call (`batch_cap` in `.claude/hooks/claim_schema.json`)",
            "  4. Dispatch:",
        ),
    ),
    (
        ".claude/hooks/claim_schema.json", 80, 79, "c4-ceiling", "schema",
        (
            '  "deny_text": {',
            '    "round_cap": ["a claim named in the call has no audit round left under the owner\'s cap of {const:C4_rounds_per_owner} audit rounds, so it could only end in ORPHANED; the call is refused whole and no claim of it is dispatched.", "decide or amend the claim at the cap (an owner PASS or a never-audited hand-off returns rounds; a ceiling orphan never audited then takes main re-audit); when the detail line names ids that still fit, dispatch again with only those ids."],',
            '  },',
        ),
    ),
)

MUST_NOT_HIT_BASE_ROWS: tuple[tuple[str, int, int, tuple[str, ...]], ...] = (
    (
        ".claude/hooks/tests/option_pipeline/fixtures/transcript_builder.py", 3, 2,
        (
            "",
            "Builds synthetic Claude Code transcripts (JSON lines) and the matching Stop payload for the seven",
            "auto-decide decisions I1 to I7 in `decisions_i58.json`, in several variants. A Stop-hook test writes",
        ),
    ),
    (
        ".claude/hooks/tests/fixtures/claim_audit/registration_replay/registered-denials.json", 2, 1,
        (
            "{",
            ' "note": "Shape of the seven recorded registered denials (main-thread callers): the denial text and its id map lines. Labels and ids here are representative of the recorded shape.",',
            ' "cases": [',
        ),
    ),
    (
        ".claude/hooks/_option_pipeline.py", 4166, 4165,
        (
            "def subagent_decision_reason(ids):",
            '    """Block reason of the SubagentStop decision hold (always offers the decisions json block fallback). The recording',
            '    rule is one long line, so it goes to the detail file (detail-file rule) and stays inline, wrapped, only when the write fails."""',
        ),
    ),
    (
        ".claude/hooks/tests/fixtures/claim_audit/guard_replay/recorded-denied-calls.json", 14, 13,
        (
            '  {',
            '    "command": "CLAUDE.md\'s claim bullet mentions `claim-step-gate`"',
            '  }',
        ),
    ),
)


# ---- Check 1: Denylist ------------------------------------------------------

def check_denylist() -> list[str]:
    authors = _canon_author_agents()
    rules = _denylist_rules(authors)

    # Verify must-hit at base (no git access) and must-not-hit rows with the same matcher.
    for rel, cited_line, start_line, want_rule, owner, slice_lines in MUST_HIT_BASE_ROWS:
        matched = _match_lines(rel, list(slice_lines), rules)
        offset = start_line - 1
        rules_at_cited = {rid for lno, rid in matched if lno + offset == cited_line}
        if want_rule not in rules_at_cited:
            raise AssertionError(
                f"must-hit base row failed ({owner}): {rel}:{cited_line} expected {want_rule!r}, got {matched}"
            )

    for rel, cited_line, start_line, slice_lines in MUST_NOT_HIT_BASE_ROWS:
        matched = _match_lines(rel, list(slice_lines), rules)
        offset = start_line - 1
        at_cited = [(lno + offset, rid) for lno, rid in matched if lno + offset == cited_line]
        if at_cited:
            raise AssertionError(f"must-not-hit row matched: {rel}:{cited_line} -> {at_cited}")

    # Scan tracked text files via `git grep` prefilter + exact Python line/window matcher,
    # plus direct scan of the T4 target subset.
    prefilter = "|".join(f"(?:{rx.pattern})" for _, rx, _, _ in rules)
    proc = subprocess.run(
        ["git", "grep", "-I", "-i", "-P", "-l", "-e", prefilter, "--", ".", ":!.laiath/tasks", ":!laiath/", ":!*.jsonl"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    if proc.returncode not in (0, 1):
        raise AssertionError(f"git grep failed (rc={proc.returncode}): {proc.stderr}")

    candidates = set(proc.stdout.splitlines())
    candidates.update({
        CANON_REL, "CLAUDE.md", SCHEMA_REL, DISPATCHER_REL,
        *(f".claude/agents/{a}.md" for a in authors),
    })

    hits: list[str] = []
    for rel in sorted(candidates):
        if rel in EXCLUDED_FILES or rel.startswith(".laiath/tasks/") or rel.startswith("laiath/") or rel.endswith(".jsonl"):
            continue
        full = os.path.join(REPO_ROOT, rel)
        if not os.path.isfile(full):
            continue
        with open(full, "rb") as fh:
            raw = fh.read()
        if b"\x00" in raw:
            continue
        lines = raw.decode("utf-8", errors="replace").splitlines()
        for lno, rid in _match_lines(rel, lines, rules):
            line_msg = f"CANON-LINT {rel}:{lno} {rid}"
            print(line_msg)
            hits.append(line_msg)
    return hits


# ---- Check 2: Required phrases ----------------------------------------------

def check_required_phrases() -> list[str]:
    canon = load_canon()
    authors = list(canon["author_agents"])
    sch = _load_schema()
    hits: list[str] = []

    def require(rel: str, needle: str, rule: str, text: str | None = None, *, ignore_case: bool = False):
        body = _read_repo_file(rel) if text is None else text
        ok = (needle.lower() in body.lower()) if ignore_case else (needle in body)
        if not ok:
            msg = f"CANON-LINT {rel}:1 {rule}"
            print(msg)
            hits.append(msg)

    # claims/<agent>-<slug>.yaml and CLAIMS-YAML: in CLAUDE.md, AGENTS.md and each author card
    for rel in ["CLAUDE.md", "AGENTS.md", *(f".claude/agents/{a}.md" for a in authors)]:
        require(rel, "claims/<agent>-<slug>.yaml", "missing-claim-path")
        require(rel, "CLAIMS-YAML:", "missing-claims-yaml")

    # author-register block in each author card
    for a in authors:
        rel = f".claude/agents/{a}.md"
        require(rel, "<!-- claim-schema:begin author-register -->", "missing-author-register-block")
        require(rel, "<!-- claim-schema:end author-register -->", "missing-author-register-block")

    # Canon clause 11 sentence
    ar_text = "\n".join(sch["text"]["author-register"])
    for rel, txt in (
        (CANON_REL, None),
        ("CLAUDE.md", None),
        (DISPATCHER_REL, None),
        (SCHEMA_REL, ar_text),
    ):
        require(rel, "no dispatch-count cap", "clause-11", txt, ignore_case=True)
        require(rel, "no open-claim ceiling", "clause-11", txt, ignore_case=True)

    # Route ids and "re-audit owner: main" in CLAUDE.md, dispatcher card, and author-register block
    for rel, txt in (("CLAUDE.md", None), (DISPATCHER_REL, None), (SCHEMA_REL, ar_text)):
        body = _read_repo_file(rel) if txt is None else txt
        for r in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"):
            if not re.search(rf"\b{r}\b", body):
                msg = f"CANON-LINT {rel}:1 missing-route-{r}"
                print(msg)
                hits.append(msg)
        require(rel, "re-audit owner: main", "missing-reaudit-owner", body)

    # hold_until in step_wait
    step_wait_text = "\n".join(sch["deny_text"]["step_wait"])
    require(SCHEMA_REL, "hold_until", "step_wait-hold_until", step_wait_text)

    # C9, refuted, and withdraw only for a never-judged claim
    require(SCHEMA_REL, "C9", "c9-phrase", ar_text)
    require(SCHEMA_REL, "refuted", "refuted-phrase", ar_text)
    require(SCHEMA_REL, "withdraw", "withdraw-phrase", ar_text)
    require(CANON_REL, "withdraw", "withdraw-never-judged")
    require(CANON_REL, "never-judged", "withdraw-never-judged")

    # Clause 18 phrases [claim-result] and NOT RELIABLE
    render_text = _read_hook_file("_claim_render.py")
    for rel, txt in ((CANON_REL, None), (".claude/hooks/_claim_render.py", render_text), (SCHEMA_REL, None)):
        require(rel, "[claim-result]", "clause-18", txt)
        require(rel, "NOT RELIABLE", "clause-18", txt)

    # Data row bypass_rule_text_present
    bypass_rows = (
        ("CLAUDE.md", ("claim-gates-off", "CLAIM_GATE_BYPASS")),
        ("AGENTS.md", ("claim-gates-off", "CLAIM_GATE_BYPASS")),
        (DISPATCHER_REL, ("claim-gates-off", "CLAIM_GATE_BYPASS", "fix first")),
    )
    for rel, needles in bypass_rows:
        body = _read_repo_file(rel)
        for needle in needles:
            if needle.lower() not in body.lower():
                msg = f"CANON-LINT {rel}:1 bypass_rule"
                print(msg)
                hits.append(msg)

    # Round-1 text-audit regression guards (refute wording across schema and docs)
    require(SCHEMA_REL, "refuted", "author-outstanding-claims-refuted",
            sch["author_block_text"]["author-outstanding-claims"][1])
    require(SCHEMA_REL, "refuted", "author-return-refuted",
            sch["text"]["author-return"][2])
    opt_name_text = "\n".join(sch["ladder_text"]["option_name"])
    require(SCHEMA_REL, "refute", "ladder-option-name-refute", opt_name_text)
    require(SCHEMA_REL, "sev" + "en", "ladder-option-name-count", opt_name_text)
    require(SCHEMA_REL, "refute", "ladder-format-refute",
            sch["text"]["ladder-format"][1])

    readme_lines = _read_repo_file(".claude/hooks/README.md").splitlines()
    handback_rows = [ln for ln in readme_lines if ln.startswith("| `claim-handback-ledger.py`")]
    handback_row = handback_rows[0] if handback_rows else ""
    for needle in ("PostToolUse", "[claim-result]", "NOT RELIABLE"):
        require(".claude/hooks/README.md", needle, "readme-handback-row", handback_row)
    if "prints nothing for any other prompt" in handback_row:
        msg = "CANON-LINT .claude/hooks/README.md:1 readme-handback-stale"
        print(msg)
        hits.append(msg)
    for prefix, rule in (
        ("| `FAIL` |", "readme-fail-row-refuted"),
        ("| `AWAITING_MAIN` |", "readme-awaiting-state-row-refuted"),
        ("| `AWAITING_MAIN` to ", "readme-awaiting-transition-row-refuted"),
    ):
        matched_rows = [ln for ln in readme_lines if ln.startswith(prefix)]
        require(".claude/hooks/README.md", "REFUTED", rule, matched_rows[0] if matched_rows else "")

    step_gate_text = _read_hook_file("claim-step-gate.py")
    require(".claude/hooks/claim-step-gate.py", "hold_types", "step-gate-hold_types", step_gate_text)
    require(".claude/hooks/claim-step-gate.py", "null_check_types", "step-gate-null_check_types", step_gate_text)

    fold_doc = _read_hook_file("_claim_fold.py").split("CLOSED =", 1)[0]
    require(".claude/hooks/_claim_fold.py", "refuted", "fold-docstring-refuted", fold_doc)

    mech_lines = _read_repo_file("docs/harness/claim-audit-hook-gate-mechanism.md").splitlines()
    c1_rows = [ln for ln in mech_lines if ln.startswith("| C1_author_blocks |")]
    require("docs/harness/claim-audit-hook-gate-mechanism.md", "retired", "mech-c1-retired",
            c1_rows[0] if c1_rows else "")

    require(".claude/agents/scope.md", "claims/scope-<slug>.yaml", "scope-card-claim-path")
    require(".claude/agents/references/scope-pr-and-capabilities.md", "claims/scope-<slug>.yaml", "scope-ref-claim-path")
    require(".claude/agents/research.md", "claims/research-<slug>.yaml", "research-card-claim-path")

    # Round-2 text-audit regression guards (role-scoped claim paths and handback guidance)
    require("AGENTS.md", "claims/scope-<slug>.yaml", "agents-md-scope-claim-path")
    require("AGENTS.md", "claims/plan-<slug>.yaml", "agents-md-plan-claim-path")
    require(".claude/agents/plan.md", "claims/research-<slug>.yaml", "plan-card-research-claim-path")
    require(".claude/commands/laiath/references/validation-testset-a-gating-and-design.md",
            "claims/red-team-<slug>.yaml", "testset-ref-redteam-claim-path")

    for rel in (".claude/agents/red-team.md", ".claude/agents/research.md"):
        body = _read_repo_file(rel)
        sec_m = re.search(r"^## Recording your decisions\b.*?(?=^## |\Z)", body, re.M | re.S)
        require(rel, "claim-return", "decisions-section-claim-return", sec_m.group(0) if sec_m else "")

    conduct = json.loads(_read_hook_file("_option_pipeline_conduct.json"))
    require(".claude/hooks/_option_pipeline_conduct.json", "claim-return",
            "conduct-subagent-decision-claim-return", str(conduct.get("subagent_decision_recording", "")))

    disp_text = _read_repo_file(DISPATCHER_REL)
    disp_lines = disp_text.splitlines()

    def _disp_row(prefix: str) -> str:
        rows = [ln for ln in disp_lines if ln.startswith(prefix)]
        return rows[0] if rows else ""

    for needle in ("amend_pending", "withdraw"):
        require(DISPATCHER_REL, needle, "dispatcher-pending-row", _disp_row("| `PENDING` |"))
    require(DISPATCHER_REL, "refute", "dispatcher-fail-row", _disp_row("| `FAIL` |"))
    require(DISPATCHER_REL, "historic", "dispatcher-orphaned-row", _disp_row("| `ORPHANED` |"))
    for needle in ("withdrawn", "superseded"):
        require(DISPATCHER_REL, needle, "dispatcher-corrected-row", _disp_row("| `CORRECTED` |"))
    require(DISPATCHER_REL, "| `REFUTED` |", "dispatcher-refuted-row", _disp_row("| `REFUTED` |"))
    cs_m = re.search(r"^## Claim states\b.*?(?=^<!--|\Z)", disp_text, re.M | re.S)
    cs_paras = [ln for ln in (cs_m.group(0).splitlines() if cs_m else [])
                if ln.strip() and not ln.startswith("#") and not ln.startswith("|") and "ceiling" in ln]
    if not any(re.search(r"historic[^\n]*ceiling", ln) for ln in cs_paras):
        msg = f"CANON-LINT {DISPATCHER_REL}:1 dispatcher-reaudit-historic-ceiling"
        print(msg)
        hits.append(msg)

    if "amendment" in sch["deny_text"]["round"][0].lower():
        msg = f"CANON-LINT {SCHEMA_REL}:1 schema-deny-round-stale-amendment"
        print(msg)
        hits.append(msg)
    if "void" in sch["deny_text"]["amended"][0].lower():
        msg = f"CANON-LINT {SCHEMA_REL}:1 schema-deny-amended-stale-void"
        print(msg)
        hits.append(msg)

    step_rows = [ln for ln in readme_lines if ln.startswith("| `claim-step-gate.py`")]
    require(".claude/hooks/README.md", "not listed in this task's claim files (claims/*.yaml)",
            "readme-step-gate-claim-files", step_rows[0] if step_rows else "")
    for prefix, rule, needles in (
        ("| `REGISTERED` |", "readme-registered-row-corrected", ("CORRECTED",)),
        ("| `PENDING` |", "readme-pending-row-corrected", ("CORRECTED",)),
        ("| `ORPHANED` |", "readme-orphaned-row-targets", ("REFUTED", "DEFERRED", "CORRECTED", "REGISTERED")),
        ("| `CORRECTED` |", "readme-corrected-row-withdrawn", ("withdrawn",)),
        ("| `PENDING` to `ORPHANED` |", "readme-pending-orphaned-never-audited", ("never-audited",)),
    ):
        matched_rows = [ln for ln in readme_lines if ln.startswith(prefix)]
        row = matched_rows[0] if matched_rows else ""
        for needle in needles:
            require(".claude/hooks/README.md", needle, rule, row)

    state_tbl_rel = ".claude/hooks/tests/claim_audit/test_claim_state_table.py"
    state_tbl_text = _read_repo_file(state_tbl_rel)
    states_m = re.search(r"\bSTATES\s*=\s*\(([^)]+)\)", state_tbl_text)
    require(state_tbl_rel, '"REFUTED"', "state-table-test-refuted", states_m.group(1) if states_m else "")
    require(state_tbl_rel, '"amend_pending"', "state-table-test-amend-pending", state_tbl_text)

    example_rel = "docs/harness/claim-entry-example.md"
    example_text = _read_repo_file(example_rel)
    for needle in ("claim_id", "withdraw", "covers_wp"):
        require(example_rel, needle, f"claim-entry-example-{needle}", example_text)

    # Round-3 text-audit regression guards (role guards, pass gate citations, and step scope)
    rec_rows = [ln for ln in readme_lines if ln.startswith("| `audit-recursion-guard.py`")]
    rec_row = rec_rows[0] if rec_rows else ""
    for needle in ("author_agents", "option-scout", "option-reviewer"):
        require(".claude/hooks/README.md", needle, "readme-recursion-guard-row", rec_row)

    pass_rows = [ln for ln in readme_lines if ln.startswith("| `claim-pass-gate.py`")]
    pass_row = pass_rows[0] if pass_rows else ""
    for needle in ("_claim_cite.cited_ids", "## Claims"):
        require(".claude/hooks/README.md", needle, "readme-pass-gate-row", pass_row)

    pass_gate_text = _read_hook_file("claim-pass-gate.py")
    for needle in ("_claim_cite.cited_ids", "## Claims"):
        require(".claude/hooks/claim-pass-gate.py", needle, "pass-gate-citation-channels", pass_gate_text)

    check_launch_doc = render_text.split("def check_launch", 1)[1].split("hdr = parse_reviewer_header", 1)[0]
    for needle in ("withdraw", "rev_exhausted"):
        require(".claude/hooks/_claim_render.py", needle, "render-check-launch-doc", check_launch_doc)

    step_doc = _read_hook_file("_claim_step.py").split("import json", 1)[0]
    for needle in ("hold_types", "null_check_types", "informational label"):
        require(".claude/hooks/_claim_step.py", needle, "step-docstring-scope", step_doc)

    # Round-4 text-audit regression guards (plan claim end states and amend_pending)
    yaml_gap_slice = _read_hook_file("_claim_step.py").split("def _yaml_gap_detail", 1)[1].split("def classify_step", 1)[0]
    for needle in ("unsatisfied claim(s)", "lack an accepted end"):
        require(".claude/hooks/_claim_step.py", needle, "step-yaml-gap-detail", yaml_gap_slice)

    ca2_rel = ".claude/hooks/tests/claim_audit/test_ca2_step_gate.py"
    ca2_text = _read_repo_file(ca2_rel)
    for needle in ("def test_f10_requires_accepted_end", "1 unsatisfied claim(s)", "lack an accepted end"):
        require(ca2_rel, needle, "ca2-f10-accepted-end", ca2_text)

    ref_model_rel = ".claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py"
    amend_doc = _read_repo_file(ref_model_rel).split("def amend(", 1)[1].split("self.expire(ts)", 1)[0]
    for needle in ("amend_pending", "amend_decided"):
        require(ref_model_rel, needle, "ref-model-amend-docstring", amend_doc)

    require("docs/harness/claim-audit-hook-gate-mechanism.md",
            "`claim-dispatch-gate.py` (`CLAIMS-YAML:`) refuses it with reason `amend_pending`",
            "mech-amend-pending-dispatch-gate")

    opt_state_rel = "docs/harness/modules/option-pipeline-v2-state-and-decisions.md"
    opt_rows = [ln for ln in _read_repo_file(opt_state_rel).splitlines()
                if ln.startswith("| `records/<lineage>__<record-id>.json`")]
    opt_row = opt_rows[0] if opt_rows else ""
    for needle in ("the main agent (main-owned; `option-scout` has no `Write`)", "main `Write`"):
        require(opt_state_rel, needle, "opt-state-records-owner", opt_row)

    # Round-5 text-audit regression guards (non-hold downstream types stay unheld)
    step_decision_slice = _read_hook_file("_claim_step.py").split("def step_decision(", 1)[1].split("def _deny_null(", 1)[0]
    require(".claude/hooks/_claim_step.py", "neither held by a blocker nor null-checked",
            "step-comment-other-not-held", step_decision_slice)

    # Round-6 text-audit regression guards (register gate bash claim path guidance)
    reg_gate_slice = (
        _read_hook_file("claim-author-register-gate.py")
        .split("def _bash_claims_paths", 1)[1]
        .split("def _already_blocked", 1)[0]
    )
    require(".claude/hooks/claim-author-register-gate.py", "`<task>/claims/<agent>-<slug>.yaml`",
            "register-gate-bash-claims-paths-agent-slug", reg_gate_slice.split("def _written_claims_paths", 1)[0])
    require(".claude/hooks/claim-author-register-gate.py", "`<task>/claims/<agent>-<slug>.yaml`",
            "register-gate-written-claims-paths-agent-slug", reg_gate_slice.split("def _written_claims_paths", 1)[1])

    funnel_s3_slice = " ".join(
        _read_repo_file(".laiath/scripts/claim_funnel.py")
        .split("  s3_counters", 1)[1]
        .split("  s5_counters", 1)[0]
        .split()
    )
    require(
        ".laiath/scripts/claim_funnel.py",
        "the legacy `C1_author_blocks` split, retired under `C8_author_hold_ceiling` which counts all held stops",
        "funnel-s3-c8-author-hold-ceiling",
        funnel_s3_slice,
    )
    require(
        ".laiath/scripts/claim_funnel.py",
        "cause in `F.HAND_CAUSES` (`ceiling`, `t4`, `idle-after-report`, `needs-main`, and historic `c1`; `handed_by_cause` splits them)",
        "funnel-s3-hand-causes",
        funnel_s3_slice,
    )

    forensics_rel = "skills/governance/telemetry-forensics/SKILL.md"
    forensics_d1_rows = [ln for ln in _read_repo_file(forensics_rel).splitlines() if ln.startswith("| **`D1`** |")]
    forensics_d1_row = forensics_d1_rows[0] if forensics_d1_rows else ""
    require(forensics_rel, "`<task>/hook-errors.jsonl` / `.laiath/.hook-errors.jsonl`",
            "telemetry-forensics-d1-hook-errors", forensics_d1_row)
    require(forensics_rel, "`telemetry_local/events.ndjson` / `.laiath/telemetry/events.ndjson`",
            "telemetry-forensics-d1-events-ndjson", forensics_d1_row)

    audit_cmd_rel = ".claude/commands/laiath/telemetry-audit.md"
    require(audit_cmd_rel, "`<task>/hook-errors.jsonl` / `.laiath/.hook-errors.jsonl`",
            "telemetry-audit-d1-hook-errors")
    require(audit_cmd_rel, "python3 .laiath/scripts/gen_claim_text.py --check",
            "telemetry-audit-gen-claim-text-path")

    fold_doc_norm = " ".join(_read_hook_file("_claim_fold.py").split("CLOSED =", 1)[0].split())
    require(
        ".claude/hooks/_claim_fold.py",
        "with a `HAND_CAUSES` cause (`ceiling`, `t4`, `idle-after-report`, `needs-main`, or historic `c1`) ends the hold",
        "fold-docstring-hand-causes",
        fold_doc_norm,
    )
    fold_free_block = _read_hook_file("_claim_fold.py").split("FREE_BLOCK =", 1)[1].split("HAND_CAUSES =", 1)[0]
    require(
        ".claude/hooks/_claim_fold.py",
        "historic C1 did not count (counts toward neither `stops` nor `blocks`;",
        "fold-free-block-c8",
        fold_free_block,
    )

    totality_rel = ".claude/hooks/tests/claim_audit/test_claim_author_totality.py"
    totality_doc = " ".join(_read_repo_file(totality_rel).split("from __future__", 1)[0].split())
    require(totality_rel, "no sequence of stops exceeds C8_author_hold_ceiling held stops.",
            "totality-c8-held-stops", totality_doc)

    hold_hook_rel = ".claude/hooks/tests/claim_audit/test_claim_author_hold_hook.py"
    require(hold_hook_rel, "# a fresh ledger: C8_author_hold_ceiling would release after five held stops",
            "hold-hook-c8-five-held-stops")

    # Round-8 artifact inventory checks (agent-types map A18)
    require(CANON_REL, "| A18 | async agent-type map |", "canon-artifact-a18-row")
    require(CANON_REL, "agent-types.<session>.json", "canon-artifact-agent-types-json")
    mech_rel = "docs/harness/claim-audit-hook-gate-mechanism.md"
    require(mech_rel, "A1-A18", "mech-artifact-inventory-a18")
    require(mech_rel, "agent-types.<session>.json", "mech-artifact-agent-types-json")

    # Round-8 main-Stop fallback cap checks (6000-char Stop ceiling)
    require(CANON_REL, "Stop: 6000", "canon-handback-stop-cap-6000")
    require(CANON_REL, "min(8500, stop_reason_max_chars)", "canon-handback-stop-cap-formula")
    require(mech_rel, "min(8500, stop_reason_max_chars)", "mech-handback-stop-cap-formula")

    # PR red-team, scope-stage, author-tool, and C4 debt checks
    require(
        ".claude/agents/red-team.md",
        "Write ONLY `<task>/report-redteam.md` (and `<task>/claims/red-team-<slug>.yaml` for claims)",
        "redteam-pr-mode-claims-yaml",
    )
    require(
        "docs/harness/scope-stage.md",
        "a named `scope` agent (`opus`, dedicated `scope/*.{json,md}` and `claims/scope-<slug>.yaml` scope)",
        "scope-stage-scope-agent-and-research",
    )
    stop_register_slice = " ".join(
        _read_hook_file("_claim_stop.py")
        .split("def register_loop(", 1)[1]
        .split("def note_step_hold(", 1)[0]
        .split()
    )
    require(
        ".claude/hooks/_claim_stop.py",
        "An author whose dispatcher call was not intercepted (historic R4 `needs-main` hand-off) hands its stop to main",
        "stop-register-loop-needs-main",
        stop_register_slice,
    )
    round_cause_slice = " ".join(
        render_text
        .split("def _round_cause(", 1)[1]
        .split("def check_launch(", 1)[0]
        .split()
    ).replace('" "', "")
    require(
        ".claude/hooks/_claim_render.py",
        "open audit debt rounds (C4_rounds_per_owner)",
        "render-round-cause-open-debt",
        round_cause_slice,
    )
    require(
        ".claude/hooks/_claim_render.py",
        "closing an open claim (PASS, REFUTED, DEFERRED, or CORRECTED) or a never-audited hand-off releases open audit debt",
        "render-round-cause-c4-release",
        round_cause_slice,
    )
    p1_gate_rel = ".claude/hooks/tests/claim_audit/test_claim_p1_gate_semantics.py"
    p1_gate_text = _read_repo_file(p1_gate_rel)
    require(p1_gate_rel, "open audit debt rounds (C4_rounds_per_owner)", "p1-gate-semantics-open-debt", p1_gate_text)
    require(
        p1_gate_rel,
        "closing an open claim (PASS, REFUTED, DEFERRED, or CORRECTED) or a never-audited hand-off releases open audit debt",
        "p1-gate-semantics-c4-release",
        p1_gate_text,
    )
    require(
        ".claude/hooks/tests/claim_audit/test_claim_route_b_offline.py",
        "def test_clm_g03b_x025_kernel_design_impl_has_agent_tool_and_the_file_says_registering_is_mandatory(self):",
        "route-b-kernel-design-impl-has-agent-tool",
    )
    require(
        ref_model_rel,
        "(`author_stop(names=...)`: an unintercepted",
        "ref-model-v16-needs-main-return",
    )
    return hits


# ---- Check 3: Set equality --------------------------------------------------

def check_set_equality() -> list[str]:
    canon_authors = _canon_author_agents()
    canon_set = set(canon_authors)
    sch = _load_schema()
    hits: list[str] = []

    def cmp_set(label: str, rel: str, got: list[str] | set[str], expected: set[str] = canon_set):
        got_list = list(got)
        if len(got_list) != len(set(got_list)) or set(got_list) != expected:
            msg = f"CANON-LINT {rel}:1 author-set-mismatch:{label}"
            print(msg)
            hits.append(msg)

    # 1. schema
    cmp_set("schema", SCHEMA_REL, sch["author_agents"])

    # 2. settings matchers
    settings = json.loads(_read_repo_file(SETTINGS_REL))
    for hook_name in ("claim-author-hold.py", "claim-author-register-gate.py"):
        groups = [
            g.get("matcher", "")
            for g in settings.get("hooks", {}).get("SubagentStop", [])
            if any(str((h.get("args") or [""])[-1]).endswith("/" + hook_name) for h in g.get("hooks", []))
        ]
        if len(groups) != 1:
            msg = f"CANON-LINT {SETTINGS_REL}:1 matcher-count:{hook_name}"
            print(msg)
            hits.append(msg)
            continue
        mm = re.fullmatch(r"\^\(([^()]+)\)\$", groups[0])
        if not mm:
            msg = f"CANON-LINT {SETTINGS_REL}:1 matcher-unanchored:{hook_name}"
            print(msg)
            hits.append(msg)
            continue
        cmp_set(f"settings:{hook_name}", SETTINGS_REL, mm.group(1).split("|"))

    # 3. gen_claim_text TARGETS
    orig_path = list(sys.path)
    try:
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _claim_schema  # noqa: F401
        import _claim_render  # noqa: F401
        scripts_dir = os.path.join(REPO_ROOT, ".laiath", "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import gen_claim_text as G  # noqa: E402
    finally:
        sys.path[:] = orig_path
    non_author_targets = {".claude/agents/claim-reviewer.md", DISPATCHER_REL}
    gen_authors = [
        t[len(".claude/agents/"):-len(".md")]
        for t in G.TARGETS
        if t not in non_author_targets and t.startswith(".claude/agents/") and t.endswith(".md")
    ]
    cmp_set("gen_claim_text", GEN_TEXT_REL, gen_authors)

    # 4. CLAUDE.md author lists
    claude_text = _read_repo_file("CLAUDE.md")
    m1 = re.search(r"the `author_agents` in `\.claude/hooks/claim_schema\.json`: ([^;\n]+)", claude_text)
    m2 = re.search(r"every author in `author_agents` of `\.claude/hooks/claim_schema\.json` \(([^)\n]+)\)", claude_text)
    for idx, m in ((1, m1), (2, m2)):
        if not m:
            msg = f"CANON-LINT CLAUDE.md:1 claude-author-list-{idx}"
            print(msg)
            hits.append(msg)
        else:
            parsed = [x.strip().strip("`") for x in m.group(1).split(",") if x.strip()]
            cmp_set(f"CLAUDE.md-list-{idx}", "CLAUDE.md", parsed)

    # 5. write-gate prefixes
    pwg = load_hook("plan-write-gate.py")
    gated_regexes = pwg._gated_claim_regexes()
    expected_gated = set(pwg.GATED_AGENTS)
    if not (expected_gated <= canon_set) or set(gated_regexes.keys()) != expected_gated:
        msg = "CANON-LINT .claude/hooks/plan-write-gate.py:1 write-gate-prefixes"
        print(msg)
        hits.append(msg)
    else:
        for agent, pat in gated_regexes.items():
            if not pat.fullmatch(f".laiath/tasks/t1/claims/{agent}-s1.yaml"):
                msg = f"CANON-LINT .claude/hooks/plan-write-gate.py:1 write-gate-prefix-{agent}"
                print(msg)
                hits.append(msg)
    return hits


# ---- Check 4: Dispatch lint -------------------------------------------------

def check_dispatch_lint() -> list[str]:
    agents_dir = os.path.join(REPO_ROOT, ".claude", "agents")
    hits: list[str] = []
    sub_rx = re.compile(r"""subagent_type\s*=\s*["']claim-reviewer["']""", re.IGNORECASE)
    tell_rx = re.compile(r"\b(?:launch|dispatch|call)\b[^.\n]{0,40}\bclaim-reviewer\b", re.IGNORECASE)

    for fname in sorted(os.listdir(agents_dir)):
        if not fname.endswith(".md"):
            continue
        rel = f".claude/agents/{fname}"
        if rel == DISPATCHER_REL:
            continue
        with open(os.path.join(agents_dir, fname), encoding="utf-8") as fh:
            for lno, line in enumerate(fh, 1):
                if sub_rx.search(line) or tell_rx.search(line):
                    msg = f"CANON-LINT {rel}:{lno} dispatch-lint"
                    print(msg)
                    hits.append(msg)
    return hits


# ---- Check 5: Canon clauses 11-18 table ------------------------------------

def check_canon_clauses() -> list[str]:
    canon_text = _read_repo_file(CANON_REL)
    claude_text = _read_repo_file("CLAUDE.md")
    sch = _load_schema()
    ar_text = "\n".join(sch["text"]["author-register"])
    fold_text = _read_hook_file("_claim_fold.py")
    schema_py_text = _read_hook_file("_claim_schema.py")

    # Table data: (clause_id, relpath, haystack_or_None, required_substrings)
    clause_rows = (
        ("clause-11", CANON_REL, canon_text, ("No dispatch-count cap, no open-claim ceiling",)),
        ("clause-11", "CLAUDE.md", claude_text, ("No dispatch-count cap, no open-claim ceiling",)),
        ("clause-12", SCHEMA_REL, ar_text, ("C4_rounds_per_owner", "open audit debt", "C9_rounds_lifetime", "withdraw: {reason}")),
        ("clause-12", SCHEMA_REL, json.dumps(sch["reserved_constants"]), ("C6_exec_" + "blocks_per_decision",)),
        ("clause-13", SCHEMA_REL, ar_text, ("R1 ", "R2 ", "R3 ", "R4 ", "R5 ", "R6 ", "R7 ", "R8 ", "re-audit owner: main")),
        ("clause-14", SCHEMA_REL, json.dumps(sch["hold_types"]), ("implement", "kernel-design-impl", "kernel-implement")),
        ("clause-14", SCHEMA_REL, "\n".join(sch["deny_text"]["step_wait"]), ("by-id dispatch prompt", "hold_until")),
        ("clause-15", SCHEMA_REL, ar_text, ("author-register" if False else "CLAIMS-YAML:", "CLAIM-BLOCKS:")),
        ("clause-16", ".claude/hooks/_claim_fold.py", fold_text, ("DECIDABLE", "REFUTED")),
        ("clause-17", SCHEMA_REL, ar_text, ("amend_pending", "amend_decided", "closed", "not_material")),
        ("clause-17", ".claude/hooks/_claim_schema.py", schema_py_text, ("def " + "is_mat" + "erial", "classify_redeclaration")),
        ("clause-18", SCHEMA_REL, sch["handback_header"], ("[claim-result]", "NOT RELIABLE")),
        ("clause-18", CANON_REL, canon_text, ("[NO CLAIM]", "[claim-result]", "NOT RELIABLE")),
    )
    hits: list[str] = []
    for clause_id, rel, body, needles in clause_rows:
        for needle in needles:
            if needle not in body:
                msg = f"CANON-LINT {rel}:1 {clause_id}"
                print(msg)
                hits.append(msg)
    if load_canon()["handback"]["cap_chars"] != {"PostToolUse": 4000, "UserPromptSubmit": 8500, "Stop": 6000}:
        msg = f"CANON-LINT {CANON_REL}:1 clause-18"
        print(msg)
        hits.append(msg)
    return hits


# ---- Check 6: Reachability --------------------------------------------------

def check_rule_reachability() -> list[str]:
    canon = load_canon()
    rules = canon["rules"]
    if not isinstance(rules, dict) or not rules:
        raise AssertionError(f"missing canon.rules in {CANON_REL}")
    inj = load_hook("inject-subagent-context.py")
    hits: list[str] = []

    for agent in canon["author_agents"]:
        rel = f".claude/agents/{agent}.md"
        card_text = _read_repo_file(rel)
        m = re.search(
            r"<!-- claim-schema:begin author-register -->\n(.*?)<!-- claim-schema:end author-register -->",
            card_text, re.S,
        )
        gen_block = m.group(1) if m else ""
        injected_block = inj.author_claim_block(agent)
        for rule_id, phrase in rules.items():
            if phrase not in gen_block:
                msg = f"CANON-LINT {rel}:1 reach-card:{rule_id}"
                print(msg)
                hits.append(msg)
            if phrase not in injected_block:
                msg = f"CANON-LINT .claude/hooks/inject-subagent-context.py:1 reach-inject:{agent}:{rule_id}"
                print(msg)
                hits.append(msg)
    return hits


# ---- Doc drift lints: file links, schema line refs, schema-derived tables ----------------
MECH_REL = "docs/harness/claim-audit-hook-gate-mechanism.md"
FILE_LINK_RE = re.compile(r"file:///|\]\([^)\s]*#L\d+")
SCHEMA_LINE_REF_RE = re.compile(r"claim_schema\.json:\d+")
# `schema key` named in the third cell of a section-2 row -> the schema list its second cell copies.
MECH_SET_KEYS = ("author_agents", "audit_agents", "downstream_known", "guarded_downstream_set", "null_check_types", "hold_types")


def file_link_findings(texts: dict[str, str]) -> list[str]:
    """`file:///` links and `#L<n>` line-anchor links in markdown (they break when the file moves or the line shifts)."""
    out = []
    for rel, text in sorted(texts.items()):
        for n, line in enumerate(text.splitlines(), 1):
            if FILE_LINK_RE.search(line):
                out.append(f"{rel}:{n} file-or-line-link")
    return out


def mech_schema_drift(doc: str, sch: dict) -> list[str]:
    """Rows of the mechanism doc that copy a schema list or constant by hand, compared to `claim_schema.json`, plus any
    `claim_schema.json:<line>` reference (the schema is cited by key name, never by line number)."""
    out = [f"line {n}: schema cited by line number" for n, line in enumerate(doc.splitlines(), 1) if SCHEMA_LINE_REF_RE.search(line)]
    seen = set()
    for n, line in enumerate(doc.splitlines(), 1):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.lstrip().startswith("|") or len(cells) < 3:
            continue
        km = re.match(r"^`(\w+)`", cells[2])
        if km and km.group(1) in MECH_SET_KEYS:
            key = km.group(1)
            seen.add(key)
            got = {x.strip() for x in re.sub(r"\s*\(\d+\)\s*$", "", cells[1]).split(",") if x.strip()}
            if got != set(sch[key]):
                out.append(f"line {n}: `{key}` row differs from the schema")
        elif cells[0] in sch.get("constants", {}) and re.fullmatch(r"\d+", cells[1]):
            seen.add(cells[0])
            if int(cells[1]) != sch["constants"][cells[0]]:
                out.append(f"line {n}: constant {cells[0]} is {sch['constants'][cells[0]]} in the schema, {cells[1]} in the doc")
    out += [f"no table row for `{k}`" for k in MECH_SET_KEYS if k not in seen]
    return out


# Mechanism doc cites are `file::symbol`, not `file:line` (lines drift on every edit); no doc line is exempt.
LINECITE_RE = re.compile(r"[A-Za-z0-9_./-]+\.(?:py|json|md|sh|yaml):\d+")
SYMBOL_CITE_RE = re.compile(r"`([A-Za-z0-9_./-]+)::([A-Za-z_][A-Za-z0-9_.]*)`")
CITE_BARE_DIRS = (".claude/hooks", ".laiath/scripts", ".claude/agents")


def mech_linecite_findings(doc: str) -> list[str]:
    """`file:line` cites of the mechanism doc (every doc line is scanned)."""
    out = []
    for n, line in enumerate(doc.splitlines(), 1):
        for m in LINECITE_RE.finditer(line):
            out.append(f"line {n}: line cite {m.group(0)}")
    return out


def _resolve_cite_path(path: str) -> str | None:
    """Absolute path of a cited file: repo-relative when it holds a `/`, else a bare name under the hook, script or agent dirs."""
    cands = [path] if "/" in path else [f"{d}/{path}" for d in CITE_BARE_DIRS]
    for rel in cands:
        full = os.path.join(REPO_ROOT, rel)
        if os.path.isfile(full):
            return full
    return None


def mech_symbol_findings(doc: str) -> list[str]:
    """`<path>::<symbol>` cites whose file does not resolve or whose symbol text (for JSON the last key segment) is absent from it."""
    out = []
    for n, line in enumerate(doc.splitlines(), 1):
        for m in SYMBOL_CITE_RE.finditer(line):
            path, sym = m.groups()
            full = _resolve_cite_path(path)
            if full is None:
                out.append(f"line {n}: {path}::{sym} file not found")
                continue
            needle = sym.split(".")[-1] if path.endswith(".json") else sym
            with open(full, encoding="utf-8", errors="replace") as fh:
                if needle not in fh.read():
                    out.append(f"line {n}: {path}::{sym} symbol not found")
    return out


GIT_C_PHRASE = "cmd: git -C <worktree> show <sha>:<path>"
# HOOK-CHANGE-TRIAGE 2026-12-24 adaptive-seats: failure was the stale fixed `4`;
# verdict: STALE-ASSERTION; evidence: docs/harness/claim-audit-hook-gate-mechanism.md line 187
# and claim_schema.json `seat_cap`; action: phrase updated.
SEAT_BUDGET_PHRASE = "audit seat budget: authors <= platform subagent cap minus the reserve per live batch"
WORKFLOW_REL = ".laiath/workflow.md"
REVIEWER_REL = ".claude/agents/claim-reviewer.md"


def worktree_budget_findings(texts: dict[str, str]) -> list[str]:
    """Required phrases of the worktree evidence rule (`git -C`) and the audit seat budget rule, keyed by repo-relative path."""
    need = {
        MECH_REL: (GIT_C_PHRASE, SEAT_BUDGET_PHRASE),
        REVIEWER_REL: (GIT_C_PHRASE,),
        WORKFLOW_REL: ("Audit seat budget",),
    }
    out = []
    for rel, phrases in need.items():
        body = texts.get(rel, "").lower()
        out += [f"{rel}: missing `{p}`" for p in phrases if p.lower() not in body]
    return out


class ClaimCanonLintTests(unittest.TestCase):
    def test_worktree_evidence_and_seat_budget_phrases(self):
        """The mechanism doc, the reviewer card and workflow.md hold the worktree `git -C` evidence line and the audit seat budget text."""
        texts = {rel: _read_repo_file(rel) for rel in (MECH_REL, REVIEWER_REL, WORKFLOW_REL)}
        self.assertEqual(worktree_budget_findings(texts), [])
        # HOOK-CHANGE-TRIAGE 2026-11-28 worktree-seat-budget: test_claim_canon_lint.py pins the worktree `git -C` evidence line and the audit seat budget text;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: the mutated copies below drop each phrase and the lint reports it, so the clean result above is not vacuous; action: test added.
        for rel, phrase in ((MECH_REL, GIT_C_PHRASE), (MECH_REL, SEAT_BUDGET_PHRASE), (REVIEWER_REL, GIT_C_PHRASE)):
            mutated = dict(texts)
            mutated[rel] = re.sub(re.escape(phrase), "x", texts[rel], flags=re.IGNORECASE)
            self.assertNotEqual(mutated[rel], texts[rel])
            self.assertEqual(len(worktree_budget_findings(mutated)), 1)
        mutated = dict(texts)
        mutated[WORKFLOW_REL] = re.sub("Audit seat budget", "x", texts[WORKFLOW_REL], flags=re.IGNORECASE)
        self.assertNotEqual(mutated[WORKFLOW_REL], texts[WORKFLOW_REL])
        self.assertEqual(len(worktree_budget_findings(mutated)), 1)

    def test_check_1_denylist(self):
        self.assertEqual(check_denylist(), [])

    def test_check_2_required_phrases(self):
        self.assertEqual(check_required_phrases(), [])

    def test_check_3_set_equality(self):
        self.assertEqual(check_set_equality(), [])

    def test_check_4_dispatch_lint(self):
        self.assertEqual(check_dispatch_lint(), [])

    def test_check_5_canon_clauses(self):
        self.assertEqual(check_canon_clauses(), [])

    def test_check_6_rule_reachability(self):
        self.assertEqual(check_rule_reachability(), [])

    def test_round4_stale_wording_guards_fire_on_a_mutated_line(self):
        """Positive control: each stale-wording rule matches a mutated line (so the repo-wide scan of check 1 is not vacuous) and
        does not match the honest `withdraw` sentence of the canon."""
        rules = _denylist_rules(_canon_author_agents())
        stale = {
            "canon-amend-voids-open-round-stale": (CANON_REL, "an amend that reaches C7 and the open round is voided."),
            "claim-funnel-amend-subcommand-stale": ("CLAUDE.md", "run `python3 .laiath/scripts/claim_funnel.py amend c1`."),
            "only-a-pass-claim-allows-stale": ("CLAUDE.md", "only a PASS claim allows a supersede."),
        }
        # HOOK-CHANGE-TRIAGE canon-lint-stale: the stale amend and supersede phrasings are flagged and the honest sentence is not;
        # failure was "the stale phrase rules were unpinned"; verdict: TEST-WRONG;
        # evidence: the stale-wording phrase rules were unpinned.
        for rid, (rel, line) in stale.items():
            with self.subTest(rid):
                self.assertIn(rid, [r for _l, r in _match_lines(rel, [line], rules)])
        honest = "`withdrawn`): the open round is voided, only the unaudited rounds are refunded, and a late vote changes nothing."
        self.assertEqual(_match_lines(CANON_REL, [honest], rules), [])

    def test_claude_md_step_13_names_routes_r1_to_r8(self):
        """R1..R8 each start a route line inside the step-13 list of CLAUDE.md (not just anywhere in the file), and the
        list names `re-audit owner: main` for the routes the step says carry it."""
        text = _read_repo_file("CLAUDE.md")
        start = text.index("  13. When an author agent's stop is held")
        end = text.index("  14. Interactively, agents never write", start)
        step = text[start:end]
        # HOOK-CHANGE-TRIAGE canon-lint-routes: R1 to R8 each start a route line inside the CLAUDE.md step 13 list;
        # failure was "the route lines were checked anywhere in the file"; verdict: TEST-WRONG;
        # evidence: the route lines were checked anywhere in the file, not inside the step 13 list.
        for n in range(1, 9):
            with self.subTest(route=f"R{n}"):
                self.assertRegex(step, rf"(?m)^\s+R{n} [a-z0-9-]+: ")
        self.assertGreaterEqual(step.count("re-audit owner: main"), 6)
        self.assertNotRegex(text[:start] + text[end:], r"(?m)^\s+R[1-8] (?:ceiling|t4|idle-after-report|needs-main|revision-cap|main-stop|timer|hook-rule):")


    def test_docs_have_no_file_or_line_links(self):
        """No `file:///` link and no `#L<n>` line link in docs/, CLAUDE.md, AGENTS.md or .claude markdown; a mutated line is flagged."""
        texts = {}
        roots = [os.path.join(REPO_ROOT, "docs"), os.path.join(REPO_ROOT, ".claude")]
        for root in roots:
            for dp, _dn, fns in os.walk(root):
                for fn in fns:
                    if fn.endswith(".md"):
                        full = os.path.join(dp, fn)
                        with open(full, encoding="utf-8", errors="replace") as fh:
                            texts[os.path.relpath(full, REPO_ROOT)] = fh.read()
        for rel in ("CLAUDE.md", "AGENTS.md"):
            texts[rel] = _read_repo_file(rel)
        self.assertEqual(file_link_findings(texts), [])
        # HOOK-CHANGE-TRIAGE doc-link-lint: new coverage for markdown links that name a local file or a line;
        # failure was "no lint for file:/// or #L<n> links"; verdict: ADDED;
        # evidence: the positive control below flags a mutated line and passes a plain link.
        self.assertEqual(len(file_link_findings({"x.md": "see [a](file:///home/a.py)\n"})), 1)
        self.assertEqual(len(file_link_findings({"x.md": "see [a](src/a.py#L10-L12)\n"})), 1)
        self.assertEqual(file_link_findings({"x.md": "see [a](src/a.py) and `a.py:10`\n"}), [])

    def test_mechanism_doc_tables_match_schema(self):
        """The hand-copied schema tables of the mechanism doc equal `claim_schema.json` (sets and constants), and no row cites the schema by line number."""
        sch = _load_schema()
        doc = _read_repo_file(MECH_REL)
        self.assertEqual(mech_schema_drift(doc, sch), [])
        # HOOK-CHANGE-TRIAGE doc-schema-drift: new coverage for the hand-copied tables; verdict: ADDED;
        # evidence: each mutation below makes the lint report a finding, so the clean result above is not vacuous.
        row = "| authors | " + ", ".join(sch["author_agents"]) + " | `author_agents` | - |"
        self.assertIn(row, doc)
        self.assertEqual(len(mech_schema_drift(doc.replace(row, row.replace("red-team, ", "")), sch)), 1)
        self.assertEqual(len(mech_schema_drift(doc.replace("| C4_rounds_per_owner | 8 |", "| C4_rounds_per_owner | 9 |"), sch)), 1)
        self.assertEqual(len(mech_schema_drift(doc + "\nsee `claim_schema.json:84`\n", sch)), 1)
        self.assertEqual(len(mech_schema_drift(doc.replace("| `hold_types` (", "| `hold_kinds` ("), sch)), 1)

    def test_mechanism_doc_has_no_line_cites(self):
        """No `file:line` cite of the mechanism doc sits on any doc line."""
        doc = _read_repo_file(MECH_REL)
        self.assertEqual(mech_linecite_findings(doc), [])
        # HOOK-CHANGE-TRIAGE 2026-11-28 linecite-ratchet: test_claim_canon_lint.py adds a line-cite ratchet lint for the mechanism doc;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: the controls below flag a cite on any line (first and last doc line included) and a mutated real doc line, and pass a symbol cite; action: test added.
        # HOOK-CHANGE-TRIAGE 2026-11-28 ratchet-removed: the ratchet range `LINECITE_PENDING` is removed (the doc conversion is finished), so the scan covers every doc line;
        # failure was "none (the conversion is done)"; verdict: TEST-STRENGTHENED; evidence: the controls below fail the scan on a cite at any line; action: allowance deleted.
        self.assertEqual(len(mech_linecite_findings("see `x.py:10`\n")), 1)
        self.assertEqual(len(mech_linecite_findings("a\nsee `x.py:10`\n")), 1)
        self.assertEqual(mech_linecite_findings("a\nsee `x.py::sym`\n"), [])
        lines = doc.splitlines()
        lines[4] += " (`_claim_ledger.py:10`)"
        self.assertEqual(len(mech_linecite_findings("\n".join(lines))), 1)

    def test_mechanism_doc_symbol_cites_resolve(self):
        """Every `<path>::<symbol>` of the mechanism doc names an existing file that holds the symbol text."""
        doc = _read_repo_file(MECH_REL)
        self.assertEqual(mech_symbol_findings(doc), [])
        self.assertGreater(len(SYMBOL_CITE_RE.findall(doc)), 20)
        # HOOK-CHANGE-TRIAGE 2026-11-28 symbol-cite-lint: test_claim_canon_lint.py adds a symbol-cite resolver lint for the mechanism doc;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: the controls below flag a missing symbol and a missing file, and pass a resolving cite; action: test added.
        self.assertEqual(mech_symbol_findings("see `audit-recursion-guard.py::AUDIT_ROLES`\n"), [])
        self.assertEqual(mech_symbol_findings("see `.claude/hooks/claim_schema.json::enums.decision_option`\n"), [])
        self.assertEqual(len(mech_symbol_findings("see `audit-recursion-guard.py::NoSuchSymbolXyz`\n")), 1)
        self.assertEqual(len(mech_symbol_findings("see `no_such_file_xyz.py::AUDIT_ROLES`\n")), 1)
        self.assertEqual(len(mech_symbol_findings("see `claim_schema.json::no_such_key_xyz`\n")), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
