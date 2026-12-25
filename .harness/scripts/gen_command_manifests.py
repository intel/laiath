#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Emit YAML manifests for the in-repo slash commands (.claude/commands/laiath/)
under .harness/skills/definitions/commands/. Idempotent — re-run safely.

    python .harness/scripts/gen_command_manifests.py           # write
    python .harness/scripts/gen_command_manifests.py --check   # compare only

Scope fields are deliberately narrow per-skill rather than repo-wide so
an agent reading the manifest understands what the command actually
touches. Tags mirror keywords in each command's doc title.
"""
from __future__ import annotations

import argparse
import pathlib
import textwrap

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / ".harness" / "skills" / "definitions" / "commands"

COMMON_TASK_SCOPE = [
    ".laiath/tasks/**/*",
    ".laiath/workspace/**/*",
    ".laiath/.sessions/*.task",
]

MANIFESTS = [
    dict(
        sid="S-504", slug="brainstorm",
        desc="Requirements discovery — AI-enhanced brainstorm workflow that interviews the user, explores the codebase, produces a task PRD",
        read=["**/*.md"],
        write=[".laiath/tasks/**/*.md"],
        prereq_k=[], tools=[],
        tags=["commands", "requirements", "brainstorm", "prd", "planning"],
    ),
    dict(
        sid="S-505", slug="break-loop",
        desc="Deep bug analysis after a symptomatic fix — re-examines root cause, prevents regression recurrence",
        read=[".laiath/workspace/**/*.md", ".laiath/tasks/**/*.md"],
        write=[".laiath/workspace/**/*.md"],
        prereq_k=[], tools=["git log", "git blame"],
        tags=["commands", "debug", "root-cause", "regression"],
    ),
    dict(
        sid="S-509", slug="code-review",
        desc="Architecture-compliance code review — cites docs/architecture/authoritative-architecture.md §7 change checklist, flags layering violations",
        read=["**/*.rs"],
        write=[], prereq_k=["docs/architecture/authoritative-architecture.md", "K-002 -- deleted, no replacement, see issue #1177"], tools=["cargo clippy"],
        tags=["commands", "code-review", "architecture", "compliance"],
    ),
    dict(
        sid="S-510", slug="create-command",
        desc="Create a new `.claude/commands/<ns>/<name>.md` slash command following the repo's skill-authoring conventions",
        read=[".claude/commands/**/*.md"],
        write=[".claude/commands/**/*.md"],
        prereq_k=[], tools=[],
        tags=["commands", "meta", "slash-command", "authoring"],
    ),
    dict(
        sid="S-511", slug="finish-work",
        desc="Pre-commit checklist — lint + test + docs-updated verification before shipping",
        read=["**/*.rs", "**/*.py", "docs/architecture/authoritative-architecture.md"],
        write=[],
        prereq_k=[],
        tools=["cargo clippy -- -D warnings", "cargo test", "git status"],
        tags=["commands", "pre-commit", "checklist", "quality-gate"],
    ),
    dict(
        sid="S-512", slug="add-skill-or-knowledge",
        desc="Register a skill / doc artifact into the `.harness/` tree (INDEX + YAML manifest + cross-links)",
        read=[".harness/INDEX.md", ".harness/INDEX-kernel.md", ".harness/skills/definitions/**/*.yaml"],
        write=[".harness/INDEX.md", ".harness/INDEX-kernel.md", ".harness/skills/definitions/**/*.yaml"],
        prereq_k=[],
        tools=["grep -ohP 'S-\\d+' .harness/INDEX.md .harness/INDEX-kernel.md"],
        tags=["commands", "harness", "knowledge", "registration", "meta"],
    ),
    dict(
        sid="S-514", slug="onboard",
        desc="Onboard a new team member to the AI-assisted workflow — walkthrough of workflow.md, architecture docs, tasks, knowledge base",
        read=[".laiath/**/*.md", ".harness/INDEX.md", "README.md"],
        write=[], prereq_k=[], tools=[],
        tags=["commands", "onboarding", "documentation", "walkthrough"],
    ),
    dict(
        sid="S-518", slug="task-design-doc",
        desc="Generate HLD / LLD / SAS / current-status design doc for a completed task — emits a single workspace file at .laiath/tasks/<task>/design-doc.md (co-located per HLD §2.1)",
        read=[
            ".laiath/tasks/**/*.md",
        ],
        write=[
            ".laiath/tasks/**/design-doc.md",
        ],
        prereq_k=[],
        tools=["python3 .laiath/scripts/task.py design-scaffold <task>"],
        tags=["commands", "design-doc", "knowledge-capture", "hld-lld-sas", "post-task"],
    ),
    dict(
        sid="S-519", slug="task-force",
        desc="Multi-agent breakthrough session — research / brainstorm / debug formations with parallel subagents + red-team + synthesizer",
        read=[".laiath/tasks/**/*.md", "**/*.md", "**/*.rs"],
        write=[], prereq_k=[],
        tools=["Agent Teams (CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1)"],
        tags=["commands", "multi-agent", "research", "brainstorm", "debug", "red-team"],
    ),
    dict(
        sid="S-530", slug="feature-registry-update",
        desc="Edit docs/features/feature-registry.yaml. Two modes: (1) interactive single-row dialog for adding a new feature or amending an existing row, walking the user through schema-validated fields; (2) autonomous --autofill mode that scans the codebase to propose evidence.* updates (code_refs, tests, metrics, log_markers, benchmarks, model_docs) for every row with missing fields, surfaces per-row diffs, and applies on accept. Always re-runs validator + render-features after edits. Does NOT mutate claimed_delivery_level / audit_status / owner / spec — human-judgment fields.",
        read=[
            "docs/features/feature-registry.yaml",
            "docs/features/feature-registry.schema.json",
            "docs/features/*.md",
            ".laiath/templates/feature-doc-template.md",
            "laiath/crates/laiath-*/src/*.rs",
            "laiath/crates/laiath-*/tests/*.rs",
            "laiath/crates/laiath-api/src/metrics.rs",
            "docs/models/*/*.md",
            "laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md",
        ],
        write=[
            "docs/features/feature-registry.yaml",
        ],
        prereq_k=[],
        tools=[
            "python .laiath/scripts/validate_feature_registry.py --check",
        ],
        tags=["commands", "features", "registry", "edit", "autofill", "evidence-mining"],
    ),
    dict(
        sid="S-565", slug="rules-reminder",
        desc="Loop-safe self-check card that re-anchors the always-on rules WITHOUT reading any file (rules inlined so periodic /loop invocation costs near-zero context): CLAUDE.md behavioral guidelines (think-before-coding / simplicity-first / surgical-changes / goal-driven), AGENTS.md key points (5-phase state machine, main-agent-orchestrates + subagent roles, all SYCL-ESIMD kernel work to kernel-design-impl, INDEX anchors), and don't-reinvent-the-wheel (check for an existing skill first for kernel optimize/compute, build, server start/stop, etc.; route no-tradeoff decisions through auto-decide), and git-as-memory (temp local commits for feature-enable/optimize/debug steps, kept out of the final PR), and resource hygiene (stop the server the moment a run finishes or errors so the single shared GPU's VRAM is freed for the next build/run/agent)",
        read=[],
        write=[],
        prereq_k=[],
        tools=[],
        tags=["commands", "meta", "behavioral-guidelines", "workflow-discipline", "loop", "self-check"],
    ),
    dict(
        sid="S-568", slug="run-case-local",
        desc="Reproduce ONE catalog quality test (or every test of one profile) locally with its exact configuration. The server CLI (--mtp-gguf/--max-concurrent/--max-ctx/--kv-cache-dtype) comes from workloads/ci-profiles/<profile>.json via resolve_ci_profile.py; the pytest node comes from workloads/tests_catalog.csv. Helper workloads/ci-profiles/resolve_run_case.py merges both and prints the server start, pytest and stop commands; the skill prints a self-contained Run Configuration block then reuses build-laiath-api + start-laiath-api + stop-laiath-api, splitting per_wl_restart profiles server-per-subcase. Read-only resolution; the single-case counterpart of run-ci-local.",
        read=[
            "workloads/ci-profiles/resolve_run_case.py",
            "workloads/ci-profiles/resolve_ci_profile.py",
            "workloads/ci-profiles/*.json",
            "workloads/tests_catalog.csv",
            "workloads/tests_e2e/**",
            "tools/server/lib_laiath_server.sh",
        ],
        write=[".laiath/tmp/run/quality-reports/*"],
        prereq_k=[],
        tools=[
            "python workloads/ci-profiles/resolve_run_case.py <TARGET> --json",
            "/laiath:build-laiath-api",
            "/laiath:start-laiath-api",
            "/laiath:stop-laiath-api",
            "python -m pytest <nodes> -q --junitxml <file>",
        ],
        tags=["commands", "perf-sweep", "quality-test", "reproduce", "server-lifecycle", "config-resolution"],
    ),
    dict(
        sid="S-579", slug="news-generation",
        desc="Regenerate the README's News section (dated Highlights + collapsed More) from closed GitHub issues/PRs, scored against a VP filter / News Score rubric and the LAIATH manifesto principles; encodes the sglang-style bullet format contract (achievement-first, single month + category tag, no issue-number citations, measured-data-only benefit numbers).",
        read=[
            "README.md",
            "docs/LAIATH_manifesto.md",
        ],
        write=["README.md"],
        prereq_k=[],
        tools=[
            "gh issue list --state closed --json number,title,closedAt",
            "gh pr list --state closed --json number,title,closedAt,mergedAt",
        ],
        tags=["commands", "news", "readme", "docs", "executive-summary"],
    ),
]


def quote(s: str) -> str:
    # Safe single-line quoting for YAML.
    if not s:
        return '""'
    bs, dq = chr(92), chr(34)
    s = s.replace(bs, bs + bs)
    if any(c in s for c in "'\":#|&!*,<>%@`"):
        return f'"{s.replace(dq, bs + dq)}"'
    return f'"{s}"'


def yaml_list(xs: list[str], indent: int) -> str:
    if not xs:
        return f"{' ' * indent}[]"
    pad = " " * indent
    return "\n".join(f'{pad}- {quote(x)}' for x in xs)


def emit(m: dict) -> str:
    lines = [
        "---",
        f'id: {m["sid"]}',
        f'name: {quote(m["slug"])}',
        f'description: {quote(m["desc"])}',
        "domain: commands",
        "scope:",
        "  read:",
        yaml_list(m["read"], 4),
        "  write:",
        yaml_list(m["write"], 4),
        "prerequisites:",
        "  knowledge:",
        yaml_list(m["prereq_k"], 4),
        "  tools:",
        yaml_list(m["tools"], 4),
        "tags:",
        yaml_list(m["tags"], 2),
        "status: active",
        f'source: {quote(".claude/commands/laiath/" + m["slug"] + ".md")}',
        "---",
        "",
    ]
    return "\n".join(lines)


def check() -> int:
    """Build every manifest in memory, compare bytes with disk (CRLF checkout
    normalised to LF, as git stores it); write nothing."""
    drift = [
        OUT / f'{m["slug"]}.yaml'
        for m in sorted(MANIFESTS, key=lambda x: x["sid"])
        if not (OUT / f'{m["slug"]}.yaml').is_file()
        or (OUT / f'{m["slug"]}.yaml').read_bytes().replace(b"\r\n", b"\n") != emit(m).encode("utf-8")
    ]
    for path in drift:
        print(f"DRIFT {path.relative_to(ROOT).as_posix()}")
    if drift:
        return 1
    print(f"MANIFESTS-CLEAN {len(MANIFESTS)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="compare in-memory manifests with disk; print MANIFESTS-CLEAN <n> or DRIFT <path>; write nothing")
    args = ap.parse_args()
    if args.check:
        return check()
    OUT.mkdir(parents=True, exist_ok=True)
    # Sort by sid for deterministic output (byte-identical on re-run).
    written = 0
    for m in sorted(MANIFESTS, key=lambda x: x["sid"]):
        out_path = OUT / f'{m["slug"]}.yaml'
        out_path.write_text(emit(m), encoding="utf-8")
        written += 1
    print(f"wrote {written} manifests to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
