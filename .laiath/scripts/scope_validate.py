#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Validator for `<task>/scope/scope.json` (schema `laiath.scope/v2`; v1 files stay valid).

Contract: plan.md `10-17-harness-scope-stage` §D2 C-SCOPE and C-API.
Wording-free: no engine feature names, no English keyword regexes. Completeness
is mechanical (every non-blank prd.md line is cited by a component `source` or
listed in `non_requirement_lines`); fidelity is structural (ids, quotes, sha).

API: `load_scope(task_dir)`, `validate(task_dir, *, gate, headless, landed, lock,
registry_root) -> [(rule, message)]` (empty = valid), `component_ids`,
`deliverables`. CLI: `scope_validate.py <task_dir> [--gate] [--headless]
[--seal] [--landed] [--lock F] [--mark] [--json] [--print-schema]`; `scope_validate.py --registry`; exit 0 valid / 1 findings / 2 usage.
`--landed` on a task created at or before SCOPE_STAGE_SINCE without scope.json prints one `scope-legacy:` line (rc 0).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path

SCHEMA_ID = "laiath.scope/v2"
SCHEMA_IDS = ("laiath.scope/v1", SCHEMA_ID)

RULES: dict[str, str] = {
    "scope-json-invalid": "scope.json is missing or not parseable JSON",
    "scope-schema": "scope.json violates the laiath.scope schema (fields, types, enums, forbidden acceptance keys)",
    "scope-quote-mismatch": "a source quote is not a normalised substring of the cited prd.md lines",
    "scope-line-unaccounted": "a non-blank prd.md line is cited by no component source and no non_requirement_lines entry",
    "scope-stale-prd": "prd_sha256 does not match prd.md",
    "scope-deliverable-missing": "an include component has no deliverables",
    "scope-duplicate-id": "a C/D/F/P/Q id occurs more than once in scope.json",
    "scope-gate-needs-user": "gate: a component is still needs-user",
    "scope-gate-blocking-question": "gate: an open question is blocking",
    "scope-needs-user-headless": "headless: needs-user and a route-user deferred item are forbidden (scope decides it itself; include + auto-decide)",
    "scope-title-nonrequirement": "the prd.md title line (first non-blank line, ATX H1) lies in non_requirement_lines",
    "scope-title-excluded": "a component citing the title line is excluded without a user decision_log entry",
    "scope-title-uncovered": "a title fragment is covered by no title-sourced include deliverable quote (nor a user-excluded/needs-user title source)",
    "scope-title-what-mismatch": "a title-sourced include deliverable's `what` does not contain its own source quote",
    "scope-dependency-unanswered": "an include deliverable has no `requires` analysis (or an empty/unevidenced entry, or evidence outside prd.md)",
    "scope-dependency-excluded": "a deliverable `requires` an id that does not exist or whose component is excluded/needs-user/deferred",
    "scope-ref-research-unsupported": "ref_research `done` without a reference_findings entry for the component, or a non-done status with an empty reason",
    "scope-dependency-self": "a deliverable `requires` its own id or its own component id",
    "scope-request-title": "scope/request.md (used when there is no prd.md) line 1 is not `# <task.json title>`",
    "scope-line-class-conflict": "a prd.md line cited as source or evidence also lies in non_requirement_lines",
    "scope-conclusions-missing": "a v2 scope.json has no `conclusions` chapter, or it is not the first key",
    "scope-v1-new": "a v1 scope.json of a task created after CONCLUSIONS_SINCE (new tasks write v2 with a conclusions chapter)",
    "scope-v1-key-retired": "a v2 scope.json carries a retired v1 key (config_dimensions, open_questions, engine_refs.config_dimensions)",
    "scope-conclusions-mismatch": "conclusions must_do/not_done do not match the include/exclude components (ids, deliverable id/what), or not_done is empty without not_done_note",
    "scope-not-done-unchecked": "a not_done item lacks the no_dependency check over exactly the must_do components, or its `how` is empty",
    "scope-reference-inconsistent": "conclusions.reference disagrees with reference_findings/components, or `Nothing referenced - <reason>` is missing when used is empty",
    "scope-assumption-unrecorded": "a decision_log entry by auto-decide has no conclusions.assumptions entry for its component",
    "scope-deferred-form": "conclusions.deferred is not one-to-one with deferred components, lacks a meaningful reason field (>= 20 chars, not boilerplate), has < 2 options or a default outside them; or a chapter file has a needs-user component or a non-empty user_questions",
    "scope-plan-decision-form": "a plan_decision lacks a field, has a choice outside options, an outcome other than include/exclude, `by` outside plan/auto-decide/user (user is forbidden headless), or sits anywhere but a deferred item",
    "scope-sealed-changed": "scope.seal.json digest differs from the current scope-authored content (deletion or rewrite), or its revision differs from scope.json's",
    "scope-seal-missing": "a plan_decision exists and there is no scope/scope.seal.json",
    "scope-gguf-uncited": "a post-cutoff task has no gguf_analysis decision, or a GGUF task does not cite a complete gguf-analysis.md in scope.json",
    "scope-capability-form": "a capability row is not in the capability graph, is excluded without a user_quote, or is deferred to a stage missing from roadmap",
    "scope-capability-quote": "a capability user_quote is absent from prd.md (source prd) or scope/request.md (source chat)",
    "scope-perf-skip-noquote": "a capability row sets perf_session skipped over a non-skipped graph default without a perf_session_quote found in prd.md/request.md",
    "scope-spec-method": "the mtp_spec row is include/deferred without a method from the graph mtp_spec methods, or names a method other than mtp without a user_quote or a method_reason; checked for model scopes created after SPEC_METHOD_SINCE",
    "scope-capability-optin": "a capability row of an opt_in graph node (turboquant_kv, vision) is include/deferred without a user_quote found in prd.md (source prd) or scope/request.md (source chat); checked for model scopes created after ROADMAP_RULES_SINCE",
    "scope-capability-incomplete":"capabilities[] lacks a row for a fixed-list capability id",
    "scope-capability-platform": "a platform override names an undeclared platform, or is excluded/deferred without its quote/stage",
    "scope-roadmap-form": "a roadmap stage names a capability with no row or a depends_on stage that does not exist",
    "scope-roadmap-order": "a stage holds a capability whose graph dependency sits in a later stage",
    "scope-platform-input-dropped": "a platform id in <task>/platforms-input.json is absent from scope platforms[] (or the file is unparsable)",
    "platform-tiers-mismatch": "a platforms[] row carries offload_tiers different from the kind-derived value (iGFX 2, dGFX 3)",
    "platform-kind-unsourced": "a platforms[] row with source user has neither a user_quote nor a matching platforms-input.json row (kind must not be guessed)",
    "scope-roadmap-platform": "a stage holding a platform-sensitive capability has exit_criteria that omit a declared platform id",
    "scope-fit-unsettled": "gate/seal, model subject with a GGUF and platforms: weights-fit.json is missing or verdict unknown (measure the platform first), or weights-fit.json device.platform_id is not a scope platforms[] id (computed for another or no platform), or verdict no-fit with no include offload row in roadmap[0] (no offload lever: the task stays blocked)",
    "scope-device-unknown": "gate/seal, model subject with an iGFX/dGFX platform: scope/machine-facts.json is absent or facts.gpu.status is not known (export the oneAPI bin dirs to PATH and re-run machine_facts.py; on Linux run it under `sg render -c`)",
    "scope-roadmap-deviation": "a model-subject roadmap stage differs (capability set or depends_on, by set not id) from capabilities.derive_roadmap and carries no deviation_reason (>= 20 non-space chars; also covers exit_criteria-neutral regrouping)",
    "scope-path-form": "a path/path_parts/score stage key, a paths_dropped row or feature_modules is malformed (or a path stage has no feature_modules)",
    "scope-path-cover": "a feature-enable scope has no roadmap, a stage without path, a path missing or repeated across stages + paths_dropped, or a capability row in no/several path stages",
    "scope-path-order": "feature-enable path stages are not in FEATURE_PATHS order or depends_on is not the previous path stage",
    "scope-path-perf-skip-noquote": "a feature-enable path stage sets perf_session skipped without a perf_session_quote found in prd.md/request.md",
    "scope-path-drop-evidence": "a paths_dropped reason or a parts_dropped entry (one per batch stage omitting cb_ar) lacks a laiath/<path>.<ext>:<line> anchor to an existing file line (tasks created after PATH_DROP_EVIDENCE_SINCE)",
    "scope-request-map-form": "request_map (optional) is not a list, has an unknown/skipped/duplicate session entry, or lacks an entry for a roadmap session",
    "scope-request-map-quote": "a requested: true request_map entry's quote is not verbatim in the request, or a requested: false entry has a reason under 15 chars",
    "scope-request-map-empty": "request_map has no requested: true entry",
}

_LINES = {"type": "string", "pattern": r"^\d+(-\d+)?$"}
_SOURCE = {"type": "object", "required": ["lines", "quote"],
           "properties": {"lines": _LINES, "quote": {"type": "string", "minLength": 1}}}
_ID = lambda p: {"type": "string", "pattern": rf"^{p}\d+$"}  # noqa: E731
_STR = {"type": "string"}

_CONCLUSIONS = {
    "type": "object",
    "required": ["must_do", "not_done", "reference", "assumptions"],
    "properties": {
        "must_do": {"type": "array", "items": {
            "type": "object", "required": ["component", "name", "deliverables"],
            "properties": {"component": _ID("C"), "name": _STR, "deliverables": {"type": "array", "items": {
                "type": "object", "required": ["id", "what"], "properties": {"id": _ID("D"), "what": _STR}}}}}},
        "not_done": {"type": "array", "items": {
            "type": "object", "required": ["component", "name", "reason", "prd", "no_dependency"],
            "properties": {
                "component": _ID("C"), "name": _STR, "reason": {"type": "string", "minLength": 1},
                "prd": {"type": "object", "required": ["lines", "quote"], "properties": {
                    "lines": {"type": "array", "minItems": 1, "items": {"type": "integer"}},
                    "quote": {"type": "string", "minLength": 1}}},
                "no_dependency": {"type": "object", "required": ["checked", "how"], "properties": {
                    "checked": {"type": "array", "items": _ID("C")}, "how": _STR}}}}},
        "not_done_note": _STR,
        "reference": {"type": "object", "required": ["used", "conclusion"], "properties": {
            "used": {"type": "array", "items": {
                "type": "object", "required": ["finding", "must_do", "how"],
                "properties": {"finding": _ID("F"), "must_do": _ID("C"), "how": {"type": "string", "minLength": 1}}}},
            "not_used": {"type": "array", "items": {
                "type": "object", "required": ["finding", "why"], "properties": {"finding": _ID("F"), "why": _STR}}},
            "conclusion": _STR}},
        "assumptions": {"type": "array", "items": {
            "type": "object", "required": ["id", "component", "assumption", "by", "correct_if_wrong"],
            "properties": {"id": _ID("A"), "component": _ID("C"), "assumption": {"type": "string", "minLength": 1},
                           "by": {"type": "string", "enum": ["auto-decide", "scope"]},
                           "correct_if_wrong": {"type": "boolean"}}}},
        "user_questions": {"type": "array", "items": {
            "type": "object",
            "required": ["id", "component", "question", "missing", "why_user_only", "options", "default"],
            "properties": {"id": _ID("Q"), "component": _ID("C"), "question": {"type": "string", "minLength": 1},
                           "missing": {"type": "string", "minLength": 1}, "why_user_only": {"type": "string", "minLength": 1},
                           "options": {"type": "array", "items": _STR}, "default": _STR}}},
        "deferred": {"type": "array", "items": {
            "type": "object",
            "required": ["id", "component", "question", "route", "missing", "why_scope_cannot", "options", "default"],
            "properties": {"id": _ID("Q"), "component": _ID("C"), "question": {"type": "string", "minLength": 1},
                           "route": {"type": "string", "enum": ["design", "user"]},
                           "missing": _STR, "why_scope_cannot": _STR, "design_will_have": _STR, "why_user_only": _STR,
                           "options": {"type": "array", "items": _STR}, "default": _STR,
                           "plan_decision": {"type": "object"}}}},
    },
}

SCHEMA: dict = {
    "type": "object",
    "required": ["schema", "task", "prd_sha256", "revision", "produced_by", "components"],
    "properties": {
        "schema": {"type": "string", "enum": list(SCHEMA_IDS)},
        "conclusions": _CONCLUSIONS,
        "task": _STR,
        "prd_sha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "gguf_analysis": {"type": "string", "enum": ["gguf-analysis.md", "none"]},
        "revision": {"type": "integer", "minimum": 1},
        "decision_log": {"type": "array", "items": {
            "type": "object", "required": ["rev", "component", "from", "to", "by", "reason"],
            "properties": {"rev": {"type": "integer", "minimum": 1}, "component": _STR, "from": _STR, "to": _STR,
                           "by": {"type": "string", "enum": ["scope", "user", "auto-decide"]}, "reason": _STR}}},
        "produced_by": {"type": "object", "required": ["agent"], "properties": {
            "agent": {"type": "string", "enum": ["scope"]}, "model": _STR, "started_at": _STR, "ended_at": _STR,
            "tool_calls": {"type": "integer", "minimum": 0}}},
        "components": {"type": "array", "items": {
            "type": "object",
            "required": ["id", "name", "kind", "source", "decision", "rationale", "ref_research"],
            "properties": {
                "id": _ID("C"), "name": _STR,
                "kind": {"type": "string", "enum": ["engine", "harness", "docs", "test", "infra", "other"]},
                "source": {"type": "array", "minItems": 1, "items": _SOURCE},
                "decision": {"type": "string", "enum": ["include", "exclude", "needs-user", "deferred"]},
                "rationale": _STR,
                "evidence": {"type": "array", "items": _STR},
                "engine_refs": {"type": "object", "properties": {
                    "feature_ids": {"type": "array", "items": _STR},
                    "property_ids": {"type": "array", "items": _STR},
                    "config_dimensions": {"type": "array", "items": _STR}}},
                "laiath_refs": {"type": "array", "items": _STR},
                "deliverables": {"type": "array", "items": {
                    "type": "object", "required": ["id", "what", "source"],
                    "properties": {"id": _ID("D"), "what": {"type": "string", "maxLength": 160}, "source": _SOURCE,
                                   "requires": {"type": "array", "items": {
                                       "type": "object", "required": ["on", "why", "evidence"],
                                       "properties": {"on": _STR, "why": _STR,
                                                      "evidence": {"type": "array", "items": _STR}}}},
                                   "requires_reason": _STR}}},
                "ref_research": {"type": "object", "required": ["status", "reason"], "properties": {
                    "status": {"type": "string", "enum": ["done", "none-found", "skipped", "not-needed"]}, "reason": _STR,
                    "searched": {"type": "array", "items": _STR}}},
            }}},
        "non_requirement_lines": {"type": "array", "items": {
            "type": "object", "required": ["lines", "class"], "properties": {
                "lines": _LINES,
                "class": {"type": "string", "enum": ["heading", "context", "constraint", "example", "meta"]}}}},
        "config_dimensions": {"type": "array", "items": {
            "type": "object", "required": ["id", "applies", "reason"], "properties": {
                "id": _STR, "applies": {"type": "boolean"}, "reason": _STR,
                "components": {"type": "array", "items": _ID("C")}}}},
        "registry_proposals": {"type": "array", "items": {
            "type": "object", "required": ["id", "kind", "label", "why"], "properties": {
                "id": _ID("P"), "kind": {"type": "string", "enum": ["feature", "config_dimension", "property"]},
                "label": _STR, "why": _STR, "components": {"type": "array", "items": _ID("C")}}}},
        "capabilities_subject": {"type": "object", "required": ["kind", "id"], "properties": {
            "kind": {"type": "string", "enum": ["model", "feature"]}, "id": _STR}},
        "capabilities": {"type": "array", "items": {
            "type": "object", "required": ["id", "state", "evidence"], "properties": {
                "id": _STR, "state": {"type": "string", "enum": ["n/a", "include", "deferred", "excluded"]},
                "evidence": _STR, "evidence_kind": {"type": "string", "enum": ["gguf-probe", "engine-graph", "user"]},
                "stage": _STR, "user_quote": _STR, "method": _STR, "method_reason": _STR,
                "user_quote_source": {"type": "string", "enum": ["prd", "chat"]},
                "platform_sensitive": {"type": "boolean"},
                "perf_session": {"type": "string", "enum": ["required", "skipped"]},
                "perf_session_quote": _STR,
                "platform_overrides": {"type": "array", "items": {
                    "type": "object", "required": ["platform", "state"], "properties": {
                        "platform": _STR, "state": {"type": "string", "enum": ["n/a", "include", "deferred", "excluded"]},
                        "stage": _STR, "user_quote": _STR}}}}}},
        "roadmap": {"type": "array", "items": {
            "type": "object", "required": ["id", "title", "depends_on", "exit_criteria", "capabilities"],
            "properties": {
                "id": _ID("S"), "title": _STR, "deviation_reason": _STR, "depends_on": {"type": "array", "items": _ID("S")},
                "exit_criteria": {"type": "array", "items": _STR}, "capabilities": {"type": "array", "items": _STR},
                "path": _STR, "path_parts": {"type": "array", "items": _STR},
                "perf_session": {"type": "string", "enum": ["required", "skipped"]},
                "perf_session_quote": _STR,
                "user_quote_source": {"type": "string", "enum": ["prd", "chat"]},
                "parts_dropped": {"type": "array", "items": {
                    "type": "object", "required": ["part", "reason"], "properties": {"part": _STR, "reason": _STR}}},
                "score": {"type": "object", "required": ["rows"], "properties": {
                    "rows": {"type": "array", "items": {"type": "object"}}}}}}},
        "paths_dropped": {"type": "array", "items": {"type": "object"}},
        "feature_modules": {"type": "array", "items": _STR},
        "platforms": {"type": "array", "items": {
            "type": "object", "required": ["id", "kind", "source"], "properties": {
                "id": {"type": "string", "pattern": r"^[a-z0-9][a-z0-9_-]*$"},
                "kind": {"type": "string", "enum": ["iGFX", "dGFX"]},
                "offload_tiers": {"type": "integer", "enum": [2, 3]},
                "source": {"type": "string", "enum": ["user", "tool"]},
                "os": {"type": "string", "enum": ["linux", "windows"]},
                "exec_target": {"type": "object", "required": ["kind", "ref"], "properties": {
                    "kind": {"type": "string", "enum": ["local", "remote"]},
                    "ref": {"type": "string", "minLength": 1}}}}}},
        "user_tests": {"type": "object", "required": ["mode"], "properties": {
            "mode": {"type": "string", "enum": ["override", "extend"]},
            "entries": {"type": "array", "items": {"type": "object", "required": ["id", "kind"], "properties": {
                "id": _STR, "kind": {"type": "string", "enum": ["perf", "quality", "e2e", "feature"]},
                "pool": _STR, "rule": _STR}}},
            "waive": {"type": "array", "items": {"type": "object", "required": ["kind"], "properties": {
                "kind": {"type": "string", "enum": ["perf", "quality", "e2e", "feature"]},
                "reason": _STR, "user_quote": {"type": "string"}}}}}},
        "reference_engines": {"type": "array", "items": {
            "type": "object", "required": ["repo", "sha", "status"], "properties": {
                "repo": _STR, "sha": _STR, "status": {"type": "string", "enum": ["fresh", "stale", "missing"]}}}},
        "reference_findings": {"type": "array", "items": {
            "type": "object", "required": ["id", "component", "repo", "path_line", "what", "borrowable"],
            "properties": {
                "id": _ID("F"), "component": _ID("C"), "repo": _STR, "path_line": _STR, "what": _STR,
                "borrowable": {"type": "string", "enum": ["yes", "partial", "no"]},
                "why": _STR, "laiath_counterpart": _STR}}},
        "open_questions": {"type": "array", "items": {
            "type": "object", "required": ["id", "component", "question", "blocking"], "properties": {
                "id": _ID("Q"), "component": _STR, "question": _STR, "blocking": {"type": "boolean"},
                "assumed": {"type": "boolean"}}}},
    },
}


def _norm_quote(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("**", "").replace("`", "")).strip().casefold()


def request_map_findings(scope: dict, src_lines) -> list[tuple[str, str]]:
    """Check the optional `request_map` (one entry per roadmap session: requested or not, with a verbatim
    request quote or a reason). The caller decides whether the key is present (`validate` calls this only
    when it is); a value that is not a list is a form finding. `src_lines` = the source doc (prd.md, else
    scope/request.md)."""
    from capabilities import roadmap_sessions
    rm = scope.get("request_map")
    if not isinstance(rm, list):
        return [("scope-request-map-form", "request_map must be a list of {stage, session, requested, quote, reason}")]
    try:
        sessions = roadmap_sessions(scope)
    except (TypeError, AttributeError):
        return [("scope-request-map-form", "roadmap is unreadable: cannot list its sessions")]
    live = {(s["stage"], s["session"]) for s in sessions if not s.get("skip_reason")}
    skipped = {(s["stage"], s["session"]) for s in sessions if s.get("skip_reason")}
    src = _norm_quote("\n".join(str(x) for x in (src_lines or [])))
    out: list[tuple[str, str]] = []
    seen: set = set()
    requested = 0
    for i, e in enumerate(rm):
        if not isinstance(e, dict):
            out.append(("scope-request-map-form", f"request_map[{i}] is not an object"))
            continue
        key = (e.get("stage"), e.get("session"))
        name = f"{key[0]}/{key[1]}"
        if key in skipped:
            out.append(("scope-request-map-form", f"request_map[{i}]: {name} is a skipped perf session (no entry)"))
            continue
        if key not in live:
            out.append(("scope-request-map-form", f"request_map[{i}]: {name} is not a roadmap session"))
            continue
        if key in seen:
            out.append(("scope-request-map-form", f"request_map[{i}]: {name} occurs more than once"))
            continue
        seen.add(key)
        flag = e.get("requested")
        if not isinstance(flag, bool):
            out.append(("scope-request-map-form", f"request_map[{i}]: {name} `requested` must be a boolean"))
        elif flag:
            requested += 1
            q = e.get("quote")
            if not isinstance(q, str) or not _norm_quote(q) or _norm_quote(q) not in src:
                out.append(("scope-request-map-quote", f"{name}: requested but its quote is not verbatim in the request"))
        elif len(str(e.get("reason") or "").strip()) < 15:
            out.append(("scope-request-map-quote", f"{name}: not requested but its reason is under 15 chars"))
    for stage, session in sorted(live - seen):
        out.append(("scope-request-map-form", f"{stage}/{session} has no request_map entry"))
    if not requested:
        out.append(("scope-request-map-empty", "no request_map entry has requested: true"))
    return out


def scope_path(task_dir) -> Path:
    return Path(task_dir) / "scope" / "scope.json"


def seal_path(task_dir) -> Path:
    return Path(task_dir) / "scope" / "scope.seal.json"


SEAL_SCHEMA_ID = "laiath.scope-seal/v1"
_SEAL_RULES = ("scope-sealed-changed", "scope-seal-missing")


def scope_authored_digest(scope: dict) -> str:
    """C-SEAL: sha256 of the canonical scope JSON with plan_decision removed from each conclusions.deferred item."""
    s = copy.deepcopy(scope)
    concl = s.get("conclusions") if isinstance(s, dict) else None
    if isinstance(concl, dict) and isinstance(concl.get("deferred"), list):
        for q in concl["deferred"]:
            if isinstance(q, dict):
                q.pop("plan_decision", None)
    blob = json.dumps(s, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _read_seal(task_dir):
    """(seal dict | None, error str | None)."""
    sp = seal_path(task_dir)
    if not sp.exists():
        return None, None
    try:
        seal = json.loads(sp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, f"{sp} is unreadable: {e}"
    if not isinstance(seal, dict):
        return None, f"{sp} is not an object"
    return seal, None


def _seal_findings(scope: dict, task_dir) -> list[tuple[str, str]]:
    seal, err = _read_seal(task_dir)
    if err:
        return [("scope-sealed-changed", err)]
    if seal is None:
        concl = scope.get("conclusions")
        has_pd = isinstance(concl, dict) and any(isinstance(q, dict) and "plan_decision" in q for q in _lst(concl.get("deferred")))
        return [("scope-seal-missing", "a plan_decision exists but scope/scope.seal.json is missing")] if has_pd else []
    out = []
    if seal.get("digest") != scope_authored_digest(scope):
        out.append(("scope-sealed-changed", "scope-authored content differs from scope.seal.json (deleted or rewritten)"))
    if seal.get("revision") != scope.get("revision"):
        out.append(("scope-sealed-changed", f"seal revision {seal.get('revision')} != scope revision {scope.get('revision')}"))
    return out


CONCLUSIONS_SINCE = "2026-10-18T04:18:26Z"  # createdTs of the task that introduced the conclusions chapter (v2)
SCOPE_STAGE_SINCE = "2026-10-17T08:06:12Z"  # createdTs of the task that introduced the scope stage (RT-44)
ENABLE_FLOW_SINCE = "2026-10-26T15:51:49Z"  # time the enable-flow (rev 10) validator edit was made; untyped tasks created at/after it follow the enable flow
CAP_GUARDS_SINCE = "2026-11-08T00:00:00Z"  # time the scope-fit-unsettled / scope-roadmap-deviation edit was made; model scopes created after it are checked
ROADMAP_RULES_SINCE = "2026-12-14T09:00:00Z"  # time the roadmap-rules edit (spec before concurrency, stage_after, opt-in rows) was made; model scopes created after it use the new derivation and the opt-in rule
FEATURE_PATHS_SINCE = "2026-11-02T01:22:03Z"  # time the feature-path validator edit was made; feature-enable scopes created after it need path stages
PATH_DROP_EVIDENCE_SINCE = "2026-12-08T04:36:57Z"  # time the path drop-evidence edit was made; feature-enable scopes created after it need anchored drops


def created_before_scope_stage(task_dir) -> bool:
    """True when task.json createdTs is <= SCOPE_STAGE_SINCE (only createdAt: its date is strictly before the
    constant's date); False for a later task or one without a creation date."""
    try:
        tj = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(tj, dict):
        return False
    ts, day = tj.get("createdTs"), tj.get("createdAt")
    if isinstance(ts, str) and ts:
        return ts <= SCOPE_STAGE_SINCE
    if isinstance(day, str) and day:
        return day[:10] < SCOPE_STAGE_SINCE[:10]
    return False


SPEC_METHOD_SINCE = "2026-12-18T02:00:00Z"  # time the spec-method edit was made; model scopes created after it name one mtp_spec method


def _created_after(task_dir, since: str) -> bool:
    """True only when task.json createdTs is strictly > `since` (or, with only createdAt, its date is strictly
    after the constant's date); False for an earlier task, one at the cutoff, or one without task.json/creation date."""
    try:
        tj = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(tj, dict):
        return False
    ts, day = tj.get("createdTs"), tj.get("createdAt")
    if isinstance(ts, str) and ts:
        return ts > since
    if isinstance(day, str) and day:
        return day[:10] > since[:10]
    return False


def enable_flow_required(task_dir) -> bool:
    """True for a task typed model-enable or feature-enable; any other typed task is False. An untyped task is
    True when createdTs >= ENABLE_FLOW_SINCE (only createdAt: its date >= the constant's date); with neither
    date (or an unreadable task.json) it is True (fail-closed). Never raises."""
    try:
        tj = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if not isinstance(tj, dict):
        return True
    meta = tj.get("meta")
    sid = meta.get("stage_id") if isinstance(meta, dict) else None
    if isinstance(sid, str) and sid:
        return False  # epic stage child: inherits S0/S1 from the parent; S6 gate covers it
    ttype = meta.get("task_type") if isinstance(meta, dict) else None
    if isinstance(ttype, str) and ttype:
        return ttype in ("model-enable", "feature-enable")
    ts, day = tj.get("createdTs"), tj.get("createdAt")
    if isinstance(ts, str) and ts:
        return ts >= ENABLE_FLOW_SINCE
    if isinstance(day, str) and day:
        return day[:10] >= ENABLE_FLOW_SINCE[:10]
    return True


def created_after_conclusions(task_dir) -> bool:
    return _created_after(task_dir, CONCLUSIONS_SINCE)


GGUF_STAGE_SINCE = "2026-10-20T13:50:41Z"  # createdTs of the task that moved GGUF analysis before scope
GGUF_FILE_RE = re.compile(r"\w\.gguf\b", re.I)
GGUF_REPO_RE = re.compile(r"\w-GGUF\b")
GGUF_ANALYSIS_FILE = "gguf-analysis.md"
GGUF_ANALYSIS_ANCHORS = ("Inputs", "Metadata diff", "Tensor diff", "Layer pattern",
                         "Tokenizer and chat template", "Nearest integrated model", "Engine impact",
                         "Kernel impact", "Risks")


def created_after_gguf_stage(task_dir) -> bool:
    return _created_after(task_dir, GGUF_STAGE_SINCE)


# one second before the createdTs (2026-10-29T10:53:05Z) of the task that added the design-time validation lints
# (`_created_after` is strict `>`): tasks created before it are in flight and see those lints as warnings
DESIGN_LINTS_SINCE = "2026-10-29T10:53:04Z"


def created_after_design_lints(task_dir) -> bool:
    return _created_after(task_dir, DESIGN_LINTS_SINCE)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


GGUF_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|/)[^\s\"'`()<>]+")  # drive-letter or absolute posix path, up to whitespace/quote/paren


def _typed_model_enable(td: Path) -> bool:
    try:
        tj = json.loads(_read_text(td / "task.json"))
    except ValueError:
        return False
    meta = tj.get("meta") if isinstance(tj, dict) else None
    return isinstance(meta, dict) and meta.get("task_type") == "model-enable"


def gguf_task(task_dir) -> bool:
    """True when the task input names a `.gguf` file or a `-GGUF` repo id, scope/scope.json declares
    gguf_analysis == GGUF_ANALYSIS_FILE, or <task>/gguf-analysis.md exists. A task typed `feature-lite` or `debug`
    (task_types.LITE_TOKENS) skips the text match: a `.gguf` it names is the model to run; only the explicit opt-ins count.
    Never raises."""
    import task_types
    td = Path(task_dir)
    if task_types.task_type(td) not in task_types.LITE_TOKENS.values():
        src = td / "prd.md"
        if not src.exists() and (td / "scope" / "request.md").exists():
            src = td / "scope" / "request.md"
        if src.exists():
            text = _read_text(src)
        else:
            try:
                tj = json.loads(_read_text(td / "task.json"))
            except ValueError:
                tj = None
            text = ""
            if isinstance(tj, dict):
                text = "\n".join(str(tj.get(k) or "") for k in ("title", "description"))
        if GGUF_FILE_RE.search(text) or GGUF_REPO_RE.search(text):
            return True
        if _typed_model_enable(td):
            if "gguf" in text.lower():
                return True
            for m in GGUF_PATH_RE.finditer(text):
                cand = m.group(0).rstrip(".,;")
                try:
                    d = Path(cand)
                    if d.is_dir() and any(d.glob("*.gguf")):
                        return True
                except (OSError, ValueError):
                    pass
    try:
        raw = json.loads(_read_text(scope_path(td)))
    except ValueError:
        raw = None
    if isinstance(raw, dict) and raw.get("gguf_analysis") == GGUF_ANALYSIS_FILE:
        return True
    return (td / GGUF_ANALYSIS_FILE).is_file() or (td / "intake.json").is_file()


def gguf_stage_required(task_dir) -> bool:
    return created_after_gguf_stage(task_dir) and gguf_task(task_dir)


def _parent_gguf_analysis(task_dir) -> Path | None:
    """An epic stage child (task.json `parent`) reuses the parent's gguf-analysis.md; None when absent."""
    td = Path(task_dir)
    try:
        parent = json.loads(_read_text(td / "task.json")).get("parent")
    except (ValueError, AttributeError):
        return None
    p = td.parent / parent / GGUF_ANALYSIS_FILE if isinstance(parent, str) and parent else None
    return p if p is not None and p.is_file() else None


def gguf_analysis_findings(task_dir) -> list[str]:
    """Empty when <task>/gguf-analysis.md exists with every anchor heading; else one message."""
    ga = Path(task_dir) / GGUF_ANALYSIS_FILE
    if not ga.is_file():
        ga = _parent_gguf_analysis(task_dir) or ga
    if not ga.is_file():
        return ["`gguf-analysis.md` is missing from the task dir (GGUF-ANALYSIS spawn: plan agent Step 0)"]
    heads = [ln for ln in _read_text(ga).splitlines() if re.match(r"^#{1,6}\s", ln)]
    missing = [a for a in GGUF_ANALYSIS_ANCHORS if not any(a.lower() in h.lower() for h in heads)]
    if missing:
        return ["`gguf-analysis.md` lacks heading(s): " + ", ".join(missing)
                + " (re-run the GGUF-ANALYSIS spawn to fill them)"]
    return []


def gguf_citation_findings(task_dir, scope) -> list[str]:
    """Citation problems of a GGUF task's scope.json: field absent / `none` -> cite it; file incomplete -> message."""
    if not isinstance(scope, dict) or scope.get("gguf_analysis") != GGUF_ANALYSIS_FILE:
        return [f"GGUF task: scope.json must cite `gguf_analysis: \"{GGUF_ANALYSIS_FILE}\"` (read the kept file first)"]
    return [f"gguf_analysis cites {GGUF_ANALYSIS_FILE} but {m}" for m in gguf_analysis_findings(task_dir)]


def load_scope(task_dir) -> dict | None:
    """Parsed scope.json, or None when absent or unparseable."""
    try:
        data = json.loads(scope_path(task_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _lst(x) -> list:
    return x if isinstance(x, list) else []


def component_ids(scope: dict, decision: str | None = None) -> list[str]:
    return [c["id"] for c in _lst(scope.get("components"))
            if isinstance(c, dict) and "id" in c and (decision is None or c.get("decision") == decision)]


def deliverables(scope: dict) -> list[dict]:
    """Deliverables of include components: dicts with id/what/component/decision."""
    out = []
    for c in _lst(scope.get("components")):
        if isinstance(c, dict) and c.get("decision") == "include":
            for d in (d for d in _lst(c.get("deliverables")) if isinstance(d, dict)):
                out.append({"id": d.get("id"), "what": d.get("what"), "component": c.get("id"), "decision": "include"})
    return out


# ---- mini schema checker (subset of JSON schema used by SCHEMA) ----

def _check(val, sch: dict, path: str, out: list) -> None:
    t = sch.get("type")
    ok = {"object": isinstance(val, dict), "array": isinstance(val, list), "string": isinstance(val, str),
          "boolean": isinstance(val, bool),
          "integer": isinstance(val, int) and not isinstance(val, bool)}.get(t, True)
    if not ok:
        out.append(f"{path or '$'}: expected {t}")
        return
    if "enum" in sch and val not in sch["enum"]:
        out.append(f"{path}: {val!r} not in {sch['enum']}")
    if t == "string":
        if "pattern" in sch and not re.search(sch["pattern"], val):
            out.append(f"{path}: {val!r} does not match {sch['pattern']}")
        if len(val) < sch.get("minLength", 0):
            out.append(f"{path}: empty")
        if len(val) > sch.get("maxLength", 10 ** 9):
            out.append(f"{path}: longer than {sch['maxLength']} chars")
    elif t == "integer" and val < sch.get("minimum", val):
        out.append(f"{path}: below minimum {sch['minimum']}")
    elif t == "object":
        for k in sch.get("required", []):
            if k not in val:
                out.append(f"{path or '$'}: missing required `{k}`")
        for k, sub in sch.get("properties", {}).items():
            if k in val:
                _check(val[k], sub, f"{path}.{k}" if path else k, out)
    elif t == "array":
        if len(val) < sch.get("minItems", 0):
            out.append(f"{path}: needs >= {sch['minItems']} item(s)")
        for i, item in enumerate(val):
            if "items" in sch:
                _check(item, sch["items"], f"{path}[{i}]", out)


def _forbidden_keys(val, path: str, out: list) -> None:
    """Acceptance criteria belong to design: reject `acceptance*` / `pass` keys anywhere."""
    if isinstance(val, dict):
        for k, v in val.items():
            if k == "pass" or k.startswith("acceptance"):
                out.append(f"{path}.{k}: acceptance criteria are not part of scope.json (design owns them)")
            _forbidden_keys(v, f"{path}.{k}", out)
    elif isinstance(val, list):
        for i, v in enumerate(val):
            _forbidden_keys(v, f"{path}[{i}]", out)


def _range(s) -> tuple[int, int] | None:
    m = re.match(r"^(\d+)(?:-(\d+))?$", s) if isinstance(s, str) else None
    if not m:
        return None
    a = int(m.group(1))
    return a, int(m.group(2) or a)


def _nested_ok(scope: dict) -> bool:
    """True when the nested shapes the id/line/dependency rules walk are well-typed (else schema findings stand alone)."""
    def lists_of(x, *, dicts: bool) -> bool:
        return isinstance(x, list) and (not dicts or all(isinstance(i, dict) for i in x))
    if scope.get("decision_log") is not None and not lists_of(scope["decision_log"], dicts=True):
        return False
    for c in scope["components"]:
        if not isinstance(c, dict):
            return False
        if (c.get("evidence") is not None and not lists_of(c["evidence"], dicts=False))                 or (c.get("source") is not None and not lists_of(c["source"], dicts=True))                 or (c.get("deliverables") is not None and not lists_of(c["deliverables"], dicts=True)):
            return False
        for d in c.get("deliverables") or []:
            if d.get("source") is not None and not isinstance(d["source"], dict):
                return False
            req = d.get("requires")
            if req is not None and not lists_of(req, dicts=True):
                return False
            if any(e.get("evidence") is not None and not lists_of(e["evidence"], dicts=False) for e in req or []):
                return False
    return True


def _iter_ids(scope: dict):
    for c in scope.get("components") or []:
        if isinstance(c, dict):
            yield c.get("id")
            for d in c.get("deliverables") or []:
                if isinstance(d, dict):
                    yield d.get("id")
    for key in ("reference_findings", "registry_proposals", "open_questions"):
        for x in scope.get(key) or []:
            if isinstance(x, dict):
                yield x.get("id")
    for key, ns in (("capabilities", "cap"), ("roadmap", "stage"), ("platforms", "plat")):
        items = scope.get(key)
        for x in items if isinstance(items, list) else []:
            if isinstance(x, dict) and isinstance(x.get("id"), str):
                yield f"{ns}:{x['id']}"
    concl = scope.get("conclusions")
    if isinstance(concl, dict):
        for key in ("assumptions", "user_questions", "deferred"):
            for x in concl.get(key) or []:
                if isinstance(x, dict):
                    yield x.get("id")


_PRD_EV_RE = re.compile(r"^prd\.md:(\d+)(?:-(\d+))?$")
_H1_RE = re.compile(r"^#\s+\S")


def _line_set(lines) -> set[int]:
    rng = _range(lines)
    return set(range(rng[0], rng[1] + 1)) if rng else set()


def _nonreq_set(scope: dict) -> set[int]:
    out: set[int] = set()
    for n in scope.get("non_requirement_lines") or []:
        out |= _line_set(n.get("lines")) if isinstance(n, dict) else set()
    return out


def _title_findings(scope: dict, plines: list[str]) -> list[tuple[str, str]]:
    """C-TITLE: the title line is a requirement and every fragment of it is delivered (structure, no wording)."""
    first = next(((i, ln) for i, ln in enumerate(plines, 1) if ln.strip()), None)
    if first is None or not _H1_RE.match(first[1]):
        return []
    t = first[0]
    title = _norm_quote(re.sub(r"^#+\s*", "", first[1]))
    out: list[tuple[str, str]] = []
    if t in _nonreq_set(scope):
        out.append(("scope-title-nonrequirement", f"prd.md:{t} (the title) is in non_requirement_lines; the title is a requirement line"))
    user_excl = {e.get("component") for e in scope.get("decision_log") or []
                 if isinstance(e, dict) and e.get("to") == "exclude" and e.get("by") == "user"}
    quotes: list[str] = []
    for c in (c for c in scope.get("components") or [] if isinstance(c, dict)):
        on_t = [s for s in c.get("source") or [] if isinstance(s, dict) and t in _line_set(s.get("lines"))]
        decision = c.get("decision")
        if on_t and decision == "exclude" and c.get("id") not in user_excl:
            out.append(("scope-title-excluded", f"{c.get('id')} cites the title line but is excluded without a user decision_log entry"))
        if decision == "include":
            for d in c.get("deliverables") or []:
                src = d.get("source") if isinstance(d, dict) else None
                if isinstance(src, dict) and src.get("lines") == str(t) and isinstance(src.get("quote"), str):
                    quotes.append(_norm_quote(src["quote"]))
                    if _norm_quote(src["quote"]) not in _norm_quote(d.get("what") or ""):
                        out.append(("scope-title-what-mismatch",
                                    f"{c.get('id')}/{d.get('id')}: `what` does not contain its title source quote {src['quote']!r}"))
        elif decision in ("needs-user", "deferred") or c.get("id") in user_excl:
            quotes += [_norm_quote(s["quote"]) for s in on_t if isinstance(s.get("quote"), str)]
    covered = [False] * len(title)
    for q in quotes:
        i = title.find(q) if q else -1
        while i >= 0:
            covered[i:i + len(q)] = [True] * len(q)
            i = title.find(q, i + 1)
    frags, cur = [], ""
    for ch, cv in zip(title, covered):
        if cv:
            frags.append(cur)
            cur = ""
        else:
            cur += ch
    frags.append(cur)
    frags = [f.strip() for f in frags if any(ch.isalnum() for ch in f)]
    if frags:
        out.append(("scope-title-uncovered",
                    "title fragment(s) covered by no title-sourced deliverable: " + "; ".join(repr(f) for f in frags)))
    return out


def _dependency_findings(scope: dict, plines: list[str]) -> list[tuple[str, str]]:
    """C-REQ: include deliverables answer `requires`; no dependency on an excluded/missing part; evidence lines are requirements."""
    out: list[tuple[str, str]] = []
    comps = [c for c in scope.get("components") or [] if isinstance(c, dict)]
    comp_dec = {c.get("id"): c.get("decision") for c in comps}
    dec_of_d = {d.get("id"): c.get("decision") for c in comps for d in c.get("deliverables") or [] if isinstance(d, dict)}
    for c in comps:
        if c.get("decision") != "include":
            continue
        for d in (d for d in c.get("deliverables") or [] if isinstance(d, dict)):
            did = f"{c.get('id')}/{d.get('id')}"
            req = d.get("requires")
            if not isinstance(req, list):
                out.append(("scope-dependency-unanswered", f"{did}: no `requires` analysis"))
                continue
            if not req and not str(d.get("requires_reason") or "").strip():
                out.append(("scope-dependency-unanswered", f"{did}: `requires` is empty and `requires_reason` is empty"))
            for e in req:
                e = e if isinstance(e, dict) else {}
                ev = [x for x in e.get("evidence") or [] if isinstance(x, str)]
                if not str(e.get("why") or "").strip() or not ev:
                    out.append(("scope-dependency-unanswered", f"{did}: requires entry on {e.get('on')!r} lacks why or evidence"))
                for x in ev:
                    m = _PRD_EV_RE.match(x)
                    if m and plines and not (1 <= int(m.group(1)) <= int(m.group(2) or m.group(1)) <= len(plines)):
                        out.append(("scope-dependency-unanswered", f"{did}: evidence {x} is outside prd.md (1-{len(plines)})"))
                on = e.get("on")
                if on in (d.get("id"), c.get("id")):
                    out.append(("scope-dependency-self", f"{did} requires {on}, its own deliverable/component"))
                elif isinstance(on, str) and re.fullmatch(r"[CD]\d+", on):
                    dec = (comp_dec if on[0] == "C" else dec_of_d).get(on)
                    if dec is None:
                        out.append(("scope-dependency-excluded", f"{did} requires {on}, which does not exist"))
                    elif dec != "include":
                        out.append(("scope-dependency-excluded", f"{did} requires {on}, whose component is {dec}"))
    used: set[int] = set()
    for c in comps:
        used |= {n for s in c.get("source") or [] if isinstance(s, dict) for n in _line_set(s.get("lines"))}
        evs = [x for x in c.get("evidence") or [] if isinstance(x, str)]
        for d in (d for d in c.get("deliverables") or [] if isinstance(d, dict)):
            if isinstance(d.get("source"), dict):
                used |= _line_set(d["source"].get("lines"))
            for e in d.get("requires") if isinstance(d.get("requires"), list) else []:
                evs += [x for x in (e.get("evidence") if isinstance(e, dict) else None) or [] if isinstance(x, str)]
        for x in evs:
            m = _PRD_EV_RE.match(x)
            if m:
                used |= set(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
    both = sorted(used & _nonreq_set(scope))
    if both:
        out.append(("scope-line-class-conflict", "prd.md line(s) " + ", ".join(map(str, both))
                    + " are cited as source/evidence and also listed in non_requirement_lines"))
    return out


_PD_BY = ("plan", "auto-decide", "user")
_REASON_MIN = 20


def _deferred_findings(scope: dict, concl: dict, comps: list, *, headless: bool) -> list[tuple[str, str]]:
    """C-DEFER: deferred components <-> conclusions.deferred items with meaningful reasons; plan_decision form."""
    out: list[tuple[str, str]] = []
    defc = [c.get("id") for c in comps if c.get("decision") == "deferred"]
    if any(c.get("decision") == "needs-user" for c in comps):
        out.append(("scope-deferred-form", "a chapter file has a needs-user component; use a deferred component and item"))
    if _lst(concl.get("user_questions")):
        out.append(("scope-deferred-form", "user_questions is replaced by conclusions.deferred; it must be empty"))
    items = [q for q in _lst(concl.get("deferred")) if isinstance(q, dict)]
    ids = [q.get("component") for q in items]
    if sorted(map(str, ids)) != sorted(map(str, defc)):
        out.append(("scope-deferred-form", f"deferred items' components {sorted(map(str, ids))} != deferred components {sorted(map(str, defc))}"))
    for q in items:
        qid = q.get("id")
        route = q.get("route")
        fields = ["missing", "why_scope_cannot"] + (["design_will_have"] if route == "design" else ["why_user_only"] if route == "user" else [])
        vals = []
        for f in fields:
            v = str(q.get(f) or "").strip()
            if len(v) < _REASON_MIN:
                out.append(("scope-deferred-form", f"{qid}: `{f}` is missing or under {_REASON_MIN} chars"))
            vals.append(_norm_quote(v))
        if len(set(vals)) != len(vals):
            out.append(("scope-deferred-form", f"{qid}: two reason fields are identical (boilerplate)"))
        opts = [o for o in _lst(q.get("options")) if isinstance(o, str)]
        if len(opts) < 2:
            out.append(("scope-deferred-form", f"{qid}: needs >= 2 options"))
        if q.get("default") not in opts:
            out.append(("scope-deferred-form", f"{qid}: default is not one of the options"))
        if route == "user" and headless:
            out.append(("scope-needs-user-headless", f"{qid}: route-user deferred item in a headless run (scope decides it itself)"))
        pd = q.get("plan_decision")
        if pd is None:
            continue
        if not isinstance(pd, dict):
            out.append(("scope-plan-decision-form", f"{qid}: plan_decision is not an object"))
            continue
        miss = [f for f in ("choice", "outcome", "basis", "by", "revision") if f not in pd]
        if miss:
            out.append(("scope-plan-decision-form", f"{qid}: plan_decision lacks {miss}"))
        if "choice" in pd and pd["choice"] not in opts:
            out.append(("scope-plan-decision-form", f"{qid}: plan_decision.choice is not one of the options"))
        if "outcome" in pd and pd["outcome"] not in ("include", "exclude"):
            out.append(("scope-plan-decision-form", f"{qid}: plan_decision.outcome must be include or exclude"))
        if "by" in pd and pd["by"] not in _PD_BY:
            out.append(("scope-plan-decision-form", f"{qid}: plan_decision.by must be one of {_PD_BY}"))
        if pd.get("by") == "user" and headless:
            out.append(("scope-plan-decision-form", f"{qid}: plan_decision.by is user in a headless run"))
        if route == "user" and not headless and "by" in pd and pd["by"] != "user":
            out.append(("scope-plan-decision-form", f"{qid}: a route-user item is answered only by the user in an interactive run (plan_decision.by must be user)"))
        if "basis" in pd and len(str(pd["basis"]).strip()) < _REASON_MIN:
            out.append(("scope-plan-decision-form", f"{qid}: plan_decision.basis is under {_REASON_MIN} chars"))
    return out


def _stray_plan_decisions(scope: dict) -> list[tuple[str, str]]:
    """A plan_decision key anywhere other than a conclusions.deferred item is a form error."""
    out: list[tuple[str, str]] = []
    concl = scope.get("conclusions")
    allowed = {id(q) for q in _lst(concl.get("deferred")) if isinstance(q, dict)} if isinstance(concl, dict) else set()

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "plan_decision" and id(o) not in allowed:
                    out.append(("scope-plan-decision-form", f"plan_decision at {path or '<root>'} is not on a deferred item"))
                walk(v, f"{path}/{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")

    walk(scope, "")
    return out


def _platform_input_findings(task_dir, platforms) -> list:
    """`<task>/platforms-input.json` rows (id/os/exec_target/user_quote) must each appear in scope platforms[].
    File absent: silent (older tasks); unparsable or not a list of id rows: one finding."""
    tiers = {"iGFX": 2, "dGFX": 3}  # derived from kind; copy of platform_measure.TIERS (scripts are independent)
    prow = [x for x in platforms if isinstance(x, dict)] if isinstance(platforms, list) else []
    pre = [("platform-tiers-mismatch", f"platform {x.get('id')!r}: offload_tiers {x['offload_tiers']!r} != {tiers[x['kind']]} derived from kind {x['kind']}")
           for x in prow if x.get("kind") in tiers and "offload_tiers" in x and x["offload_tiers"] != tiers[x["kind"]]]
    p = Path(task_dir) / "platforms-input.json"
    inp = None
    if p.is_file():
        try:
            inp = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(inp, dict):
                inp = inp.get("platforms", inp.get("rows"))
            ids = [r["id"] for r in inp]
        except (OSError, ValueError, TypeError, KeyError):
            return pre + [("scope-platform-input-dropped", "platforms-input.json is unparsable (expect a list of rows with an id)")]
    pre += [("platform-kind-unsourced", f"platform {x.get('id')!r}: source user without user_quote or a matching platforms-input.json row")
            for x in prow if x.get("source") == "user" and not x.get("user_quote")
            and not any(isinstance(r, dict) and r.get("id") == x.get("id") for r in (inp or []))]
    if inp is None:
        return pre
    have = {x.get("id") for x in platforms if isinstance(x, dict)} if isinstance(platforms, list) else set()
    return pre + [("scope-platform-input-dropped", f"platform input id {i!r} is absent from scope platforms[]")
                  for i in ids if i not in have]


def _quote_in(out: list, row: dict, q: str, where: str, prd_lines, request_lines,
              rule: str = "scope-capability-quote") -> None:
    """Append (rule, ...) when `q` is not in the text row.user_quote_source names; a None text skips the check."""
    src = row.get("user_quote_source") or "prd"
    lines, name = (request_lines, "scope/request.md") if src == "chat" else (prd_lines, "prd.md")
    if lines is not None and _norm_quote(q) not in _norm_quote("\n".join(lines)):
        out.append((rule, f"{where}: user_quote is not in {name} (user_quote_source {src})"))


def capability_findings(caps, platforms, stages, prd_lines, graph, request_lines=None) -> list[tuple[str, str]]:
    """Capability table / roadmap rules. Tolerates malformed shapes (schema reports those).
    prd_lines / request_lines None skips the quote check against that text."""
    out: list[tuple[str, str]] = []
    if not isinstance(caps, list):
        return out
    rows = [r for r in caps if isinstance(r, dict)]
    stages = [s for s in stages if isinstance(s, dict)] if isinstance(stages, list) else []
    plats = {p.get("id") for p in platforms if isinstance(p, dict)} if isinstance(platforms, list) else set()
    stage_ids = {s.get("id") for s in stages}
    nodes = {n.get("id"): n for n in (graph or {}).get("nodes", []) if isinstance(n, dict)}

    def quote_in(row: dict, q: str, where: str) -> None:
        _quote_in(out, row, q, where, prd_lines, request_lines)

    def state_form(o: dict, where: str, rule: str, row: dict) -> None:
        st, q = o.get("state"), o.get("user_quote")
        has_q = isinstance(q, str) and q.strip()
        if st == "excluded":
            if not has_q and not (nodes.get(row.get("id")) or {}).get("opt_in"):
                out.append((rule, f"{where}: excluded needs a non-empty user_quote"))
        if has_q:
            quote_in(row, q, where)
        if st == "deferred" and o.get("stage") not in stage_ids:
            out.append((rule, f"{where}: deferred stage {o.get('stage')!r} is not in roadmap"))

    for r in rows:
        rid = r.get("id")
        if nodes and rid not in nodes:
            out.append(("scope-capability-form", f"{rid}: not a capability in the capability graph"))
        state_form(r, str(rid), "scope-capability-form", r)
        if r.get("perf_session") == "skipped" and (nodes.get(rid) or {}).get("perf_session", "required") != "skipped":
            pq = r.get("perf_session_quote")
            if not (isinstance(pq, str) and pq.strip()):
                out.append(("scope-perf-skip-noquote", f"{rid}: perf_session skipped over a required default needs a perf_session_quote"))
            else:
                quote_in(r, pq, f"{rid} perf_session_quote")
        for o in r.get("platform_overrides") or []:
            if not isinstance(o, dict):
                continue
            where = f"{rid} override {o.get('platform')}"
            if o.get("platform") not in plats:
                out.append(("scope-capability-platform", f"{where}: platform is not declared in platforms[]"))
            state_form(o, where, "scope-capability-platform", r)
    have = {r.get("id") for r in rows}
    for nid in nodes:
        if nid not in have:
            out.append(("scope-capability-incomplete", f"{nid}: fixed-list capability has no row in capabilities[]"))

    where_stage: dict = {}
    for k, s in enumerate(stages):
        sid = s.get("id")
        for c in s.get("capabilities") or []:
            where_stage.setdefault(c, k)
            if c not in have:
                out.append(("scope-roadmap-form", f"{sid}: capability {c} has no row in capabilities[]"))
        for d in s.get("depends_on") or []:
            if d not in stage_ids:
                out.append(("scope-roadmap-form", f"{sid}: depends_on unknown stage {d}"))
    for k, s in enumerate(stages):
        for c in s.get("capabilities") or []:
            for d in (nodes.get(c) or {}).get("depends_on", []):
                if d in where_stage and where_stage[d] > k:
                    out.append(("scope-roadmap-order", f"{s.get('id')}: {c} needs {d}, which is in a later stage"))
    sens = {r.get("id") for r in rows if r.get("platform_sensitive") is True}
    sens |= {i for i, n in nodes.items() if n.get("platform_sensitive") is True}
    for s in stages:
        if not plats or not any(c in sens for c in s.get("capabilities") or []):
            continue
        crit = " ".join(str(x) for x in s.get("exit_criteria") or [])
        for p in sorted(str(x) for x in plats):
            if p not in crit:
                out.append(("scope-roadmap-platform", f"{s.get('id')}: exit_criteria omit platform {p}"))
    return out


def _nonneg(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0


def _fe_path_trigger(scope: dict, task_dir) -> bool:
    """Feature-enable scope, not a stage child, task created after FEATURE_PATHS_SINCE."""
    try:
        tj = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tj = {}
    meta = tj.get("meta") if isinstance(tj, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    if isinstance(meta.get("stage_id"), str) and meta["stage_id"]:
        return False
    if not _created_after(task_dir, FEATURE_PATHS_SINCE):
        return False
    subj = scope.get("capabilities_subject")
    return (scope.get("task_type") == "feature-enable" or meta.get("task_type") == "feature-enable"
            or (isinstance(subj, dict) and subj.get("kind") == "feature"))


def _model_cap_trigger(scope: dict, task_dir) -> bool:
    """Model capability subject, not a stage child, task created after CAP_GUARDS_SINCE."""
    try:
        tj = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tj = {}
    meta = tj.get("meta") if isinstance(tj, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    if isinstance(meta.get("stage_id"), str) and meta["stage_id"]:
        return False
    if not _created_after(task_dir, CAP_GUARDS_SINCE):
        return False
    subj = scope.get("capabilities_subject")
    return isinstance(subj, dict) and subj.get("kind") == "model"


def _fit_verdict(task_dir):
    try:
        v = json.loads((Path(task_dir) / "weights-fit.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return v.get("verdict") if isinstance(v, dict) else None


def _optin_findings(scope: dict, graph, prd_lines, request_lines) -> list[tuple[str, str]]:
    """An opt_in node's row may be include/deferred only with a user_quote found in the text its source names."""
    nodes = {n.get("id"): n for n in (graph or {}).get("nodes", []) if isinstance(n, dict)}
    out: list[tuple[str, str]] = []
    for r in scope.get("capabilities") or []:
        if not isinstance(r, dict) or not (nodes.get(r.get("id")) or {}).get("opt_in"):
            continue
        if r.get("state") not in ("include", "deferred"):
            continue
        q = r.get("user_quote")
        if not (isinstance(q, str) and q.strip()):
            out.append(("scope-capability-optin", f"{r.get('id')}: opt-in capability is {r.get('state')} without a user_quote (the user must ask for it explicitly)"))
        else:
            _quote_in(out, r, q, f"{r.get('id')} opt-in", prd_lines, request_lines, "scope-capability-optin")
    return out


def _spec_method_findings(scope: dict, graph) -> list[tuple[str, str]]:
    """The mtp_spec row names one method from the graph list; a method other than mtp needs the user's words or a reason."""
    node = next((n for n in (graph or {}).get("nodes", []) if isinstance(n, dict) and n.get("id") == "mtp_spec"), {})
    methods = node.get("methods") or []
    out: list[tuple[str, str]] = []
    for r in scope.get("capabilities") or []:
        if not isinstance(r, dict) or r.get("id") != "mtp_spec" or r.get("state") not in ("include", "deferred"):
            continue
        m = r.get("method")
        if m not in methods:
            out.append(("scope-spec-method", f"mtp_spec: method {m!r} is missing or not one of {methods}"))
        elif f"{m}_spec" != r.get("id") and not str(r.get("user_quote") or "").strip() and not str(r.get("method_reason") or "").strip():
            out.append(("scope-spec-method", f"mtp_spec: method {m} is not mtp: copy the user's words into user_quote "
                                             f"or write method_reason (the evidence, and why not mtp)"))
    return out


def _roadmap_deviation_findings(scope: dict, task_dir, graph) -> list[tuple[str, str]]:
    import capabilities
    rows = [r for r in scope["capabilities"] if isinstance(r, dict)]
    plats = [p.get("id") for p in _lst(scope.get("platforms")) if isinstance(p, dict) and p.get("id")]
    try:
        exp = capabilities.derive_roadmap(rows, graph or None, plats, _fit_verdict(task_dir),
                                          stage_rules=_created_after(task_dir, ROADMAP_RULES_SINCE))
    except Exception:  # noqa: BLE001 - malformed rows are reported by the schema/form rules
        return []
    stages = [s for s in _lst(scope.get("roadmap")) if isinstance(s, dict)]
    caps_of = {s.get("id"): frozenset(c for c in _lst(s.get("capabilities")) if isinstance(c, str)) for s in stages}
    exp_by = {frozenset(s["capabilities"]): s for s in exp}
    exp_caps = {s["id"]: frozenset(s["capabilities"]) for s in exp}
    out = []
    for s in stages:
        sid, cs = s.get("id"), caps_of.get(s.get("id"), frozenset())
        if not cs:
            continue
        e = exp_by.get(cs)
        if e is None:
            why = f"capability set {sorted(cs)} matches no derived stage"
        else:
            sdep = frozenset(caps_of.get(d, frozenset()) for d in _lst(s.get("depends_on")))
            edep = frozenset(exp_caps[d] for d in e["depends_on"])
            if sdep == edep:
                continue
            why = "depends_on differs from the derived stage"
        reason = s.get("deviation_reason")
        if isinstance(reason, str) and len(re.sub(r"\s", "", reason)) >= 20:
            continue
        out.append(("scope-roadmap-deviation", f"{sid}: {why}; add deviation_reason"))
    return out


def _fit_findings(scope: dict, task_dir, graph) -> list[tuple[str, str]]:
    if not _lst(scope.get("platforms")):
        return []
    try:
        intake = json.loads((Path(task_dir) / "intake.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(intake, dict) or not intake.get("gguf_path"):
        return []
    verdict = _fit_verdict(task_dir)
    if verdict in ("fit", "no-fit"):
        try:
            wf = json.loads((Path(task_dir) / "weights-fit.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            wf = {}
        dev = wf.get("device") if isinstance(wf, dict) else None
        pid = dev.get("platform_id") if isinstance(dev, dict) else None
        ids = [p.get("id") for p in _lst(scope.get("platforms")) if isinstance(p, dict) and p.get("id")]
        if pid not in ids:
            return [("scope-fit-unsettled", f"weights-fit.json was computed for platform {pid or 'null'}, scope declares "
                                            f"{', '.join(map(str, ids)) or 'none'}; re-run machine_facts.py with the oneAPI bin dirs "
                                            "exported to PATH, then `python .laiath/scripts/weights_fit.py --task "
                                            f"{task_dir} --platform {ids[0] if ids else '<id>'}`")]
    if verdict == "fit":
        return []
    if verdict != "no-fit":  # file absent, unreadable or verdict unknown
        return [("scope-fit-unsettled", "measure the platform first (LAIATH_GPU_EXEC / platform_measure.py, then "
                                        f"`python .laiath/scripts/weights_fit.py --task {task_dir}`); scope must not seal or "
                                        "push offload into S1 on an unknown fit")]
    nodes = {n.get("id"): n for n in (graph or {}).get("nodes", []) if isinstance(n, dict)}
    rm = _lst(scope.get("roadmap"))
    s1 = set(_lst(rm[0].get("capabilities"))) if rm and isinstance(rm[0], dict) else set()
    for r in _lst(scope.get("capabilities")):
        if (isinstance(r, dict) and r.get("state") == "include" and r.get("id") in s1
                and (nodes.get(r.get("id")) or {}).get("layer") == "offload"):
            return []
    return [("scope-fit-unsettled", "weights do not fit and no offload lever: scope/main must remind the user (a dense "
                                    "model that does not fit cannot be served on this box); the task stays blocked")]


def _device_findings(scope: dict, task_dir) -> list[tuple[str, str]]:
    if not any(isinstance(p, dict) and p.get("kind") in ("iGFX", "dGFX") for p in _lst(scope.get("platforms"))):
        return []
    try:
        mf = json.loads((Path(task_dir) / "scope" / "machine-facts.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        mf = {}
    facts = mf.get("facts") if isinstance(mf, dict) else None
    gpu = facts.get("gpu") if isinstance(facts, dict) else None
    if isinstance(gpu, dict) and gpu.get("status") == "known":
        return []
    return [("scope-device-unknown", "device facts unknown: export the oneAPI bin dirs to PATH and re-run "
                                     "`python .laiath/scripts/machine_facts.py` (setvars.bat is not usable on this box); on Linux run it under "
                                     "`sg render -c \"python3 .laiath/scripts/machine_facts.py ...\"` so the render group exposes the GPU")]


_DROP_ANCHOR = re.compile(r"(laiath/[\w./-]+\.(?:rs|py|cpp|hpp|h|sycl|c)):(\d+)(?!\d)")


def path_findings(scope: dict, task_dir) -> list[tuple[str, str]]:
    """plan.md C2 path rules: form for any scope carrying path keys; cover/order on the FE trigger."""
    from capabilities import FEATURE_PATHS, PATH_PARTS, SCORE_ROWS
    out: list[tuple[str, str]] = []
    road = scope.get("roadmap")
    stages = [s for s in road if isinstance(s, dict)] if isinstance(road, list) else []
    pstages = [s for s in stages if "path" in s]
    dropped = scope.get("paths_dropped")
    has_keys = (any(k in s for s in stages for k in ("path", "path_parts", "score"))
                or "paths_dropped" in scope or "feature_modules" in scope)
    trigger = _fe_path_trigger(scope, task_dir)
    if not has_keys and not trigger:
        return out

    def form(msg):
        out.append(("scope-path-form", msg))

    for s in stages:
        sid = s.get("id")
        if not any(k in s for k in ("path", "path_parts", "score")):
            continue
        p, parts, score = s.get("path"), s.get("path_parts"), s.get("score")
        if p not in FEATURE_PATHS:
            form(f"{sid}: path {p!r} is not one of {list(FEATURE_PATHS)}")
        allowed = list(PATH_PARTS.get(p, ())) if isinstance(p, str) else []
        if not (isinstance(parts, list) and parts and all(isinstance(x, str) for x in parts)
                and len(set(parts)) == len(parts) and all(x in allowed for x in parts)
                and parts == [x for x in allowed if x in parts]):
            form(f"{sid}: path_parts {parts!r} is not a non-empty ordered subset of {allowed}")
        rows = score.get("rows") if isinstance(score, dict) else None
        ok = isinstance(rows, list) and len(rows) == len(SCORE_ROWS)
        if ok:
            for r, name in zip(rows, SCORE_ROWS):
                if not (isinstance(r, dict) and r.get("row") == name
                        and _nonneg(r.get("engine")) and _nonneg(r.get("kernel"))):
                    ok = False
        if not ok:
            form(f"{sid}: score needs {len(SCORE_ROWS)} rows in order {list(SCORE_ROWS)} with non-negative numeric engine/kernel")
    if "paths_dropped" in scope:
        if not isinstance(dropped, list):
            form("paths_dropped is not a list")
        else:
            for i, d in enumerate(dropped):
                if not (isinstance(d, dict) and d.get("path") in FEATURE_PATHS
                        and isinstance(d.get("reason"), str) and d["reason"].strip()):
                    form(f"paths_dropped[{i}]: needs path in {list(FEATURE_PATHS)} and a non-empty reason")
    fm = scope.get("feature_modules")
    if pstages or "feature_modules" in scope:
        if not (isinstance(fm, list) and fm and all(isinstance(x, str) and x.strip() for x in fm)
                and len(set(fm)) == len(fm)):
            form("feature_modules must be a non-empty list of unique non-empty strings")

    if not trigger:
        return out
    if not stages:
        out.append(("scope-path-cover", "feature-enable scope has no roadmap of path stages"))
        return out
    for s in stages:
        if "path" not in s:
            out.append(("scope-path-cover", f"{s.get('id')}: roadmap stage has no path"))
    seen = [s.get("path") for s in pstages]
    seen += [d.get("path") for d in dropped if isinstance(d, dict)] if isinstance(dropped, list) else []
    for fp in FEATURE_PATHS:
        if seen.count(fp) != 1:
            out.append(("scope-path-cover", f"path {fp} appears {seen.count(fp)} times across path stages + paths_dropped (need exactly 1)"))
    caps = scope.get("capabilities")
    if isinstance(caps, list):
        for c in caps:
            if isinstance(c, dict) and c.get("state") in ("include", "deferred"):
                n = sum(1 for s in pstages if c.get("id") in (s.get("capabilities") or []))
                if n != 1:
                    out.append(("scope-path-cover", f"capability {c.get('id')} ({c.get('state')}) sits in {n} path stages (need exactly 1)"))
    order = [s for s in pstages if s.get("path") in FEATURE_PATHS]
    idx = [FEATURE_PATHS.index(s["path"]) for s in order]
    if idx != sorted(idx):
        out.append(("scope-path-order", f"path stages are not in {list(FEATURE_PATHS)} order"))
    for k, s in enumerate(order):
        want = [order[k - 1].get("id")] if k else []
        if s.get("depends_on") != want:
            out.append(("scope-path-order", f"{s.get('id')}: depends_on {s.get('depends_on')!r} must be {want!r}"))

    def read_lines(p):
        try:
            return p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return None
    prd_lines = read_lines(Path(task_dir) / "prd.md")
    req_lines = read_lines(Path(task_dir) / "scope" / "request.md")
    for s in pstages:
        if s.get("perf_session") != "skipped":
            continue
        pq = s.get("perf_session_quote")
        if not (isinstance(pq, str) and pq.strip()):
            out.append(("scope-path-perf-skip-noquote", f"{s.get('id')}: path stage perf_session skipped needs a perf_session_quote"))
        else:
            _quote_in(out, s, pq, f"{s.get('id')} perf_session_quote", prd_lines, req_lines,
                      rule="scope-path-perf-skip-noquote")

    # parts_dropped form (any task): each entry names a part of the stage's path that path_parts omits
    for s in pstages:
        pd = s.get("parts_dropped")
        if pd is None:
            continue
        allowed = [x for x in PATH_PARTS.get(s.get("path"), ()) if x not in (s.get("path_parts") or [])]
        if not isinstance(pd, list):
            form(f"{s.get('id')}: parts_dropped is not a list")
            continue
        for i, d in enumerate(pd):
            if not (isinstance(d, dict) and d.get("part") in allowed
                    and isinstance(d.get("reason"), str) and d["reason"].strip()):
                form(f"{s.get('id')}: parts_dropped[{i}] needs a part of {s.get('path')} absent from path_parts ({allowed}) and a non-empty reason")

    if not _created_after(task_dir, PATH_DROP_EVIDENCE_SINCE):
        return out
    root = REPO_ROOT if (REPO_ROOT / "laiath").is_dir() else None

    def anchored(reason) -> str | None:
        """None when `reason` holds a laiath/<path>.<ext>:<line> anchor (existing file, line in range); else why not."""
        m = _DROP_ANCHOR.search(reason) if isinstance(reason, str) else None
        if not m:
            return "no laiath/<path>.<rs|py|cpp|hpp|h|sycl|c>:<line> anchor"
        if root is None:
            return None
        f = root / m.group(1)
        try:
            n = len(f.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            return f"{m.group(1)} does not exist under the repo root"
        if not 1 <= int(m.group(2)) <= n:
            return f"line {m.group(2)} is outside {m.group(1)} ({n} lines)"
        return None

    for i, d in enumerate(dropped if isinstance(dropped, list) else []):
        if isinstance(d, dict):
            why = anchored(d.get("reason"))
            if why:
                out.append(("scope-path-drop-evidence", f"paths_dropped[{i}] ({d.get('path')}): {why}"))
    for s in pstages:
        pp = s.get("path_parts")
        if not isinstance(pp, list):
            continue
        pd = s.get("parts_dropped")
        pd = [d for d in pd if isinstance(d, dict)] if isinstance(pd, list) else []
        for part in PATH_PARTS.get(s.get("path"), ()):
            if part in pp:
                continue
            ent = next((d for d in pd if d.get("part") == part), None)
            if ent is None:
                out.append(("scope-path-drop-evidence", f"{s.get('id')}: path_parts omit {part} with no parts_dropped entry"))
                continue
            why = anchored(ent.get("reason"))
            if why:
                out.append(("scope-path-drop-evidence", f"{s.get('id')}: parts_dropped {part}: {why}"))
    return out


def _conclusions_findings(scope: dict, task_dir, *, headless: bool, chapter_ok: bool) -> list[tuple[str, str]]:
    """C-CONCL: version/key rules, then the chapter's structural agreement with components and findings (wording-free)."""
    out: list[tuple[str, str]] = []
    v2 = scope.get("schema") == SCHEMA_ID
    concl = scope.get("conclusions")
    if v2:
        if "conclusions" not in scope or next(iter(scope)) != "conclusions":
            out.append(("scope-conclusions-missing", "a v2 scope.json needs `conclusions` as its first key"))
        for k in ("config_dimensions", "open_questions"):
            if k in scope:
                out.append(("scope-v1-key-retired", f"`{k}` is a v1 key; v2 files must not carry it"))
        for c in (c for c in _lst(scope.get("components")) if isinstance(c, dict)):
            refs = c.get("engine_refs")
            if isinstance(refs, dict) and "config_dimensions" in refs:
                out.append(("scope-v1-key-retired", f"{c.get('id')}: engine_refs.config_dimensions is a v1 key"))
    elif scope.get("schema") == SCHEMA_IDS[0] and created_after_conclusions(task_dir):
        out.append(("scope-v1-new", f"v1 scope.json of a task created after CONCLUSIONS_SINCE {CONCLUSIONS_SINCE}; write laiath.scope/v2"))
    out += _stray_plan_decisions(scope)
    if not isinstance(concl, dict):
        if any(isinstance(c, dict) and c.get("decision") == "deferred" for c in _lst(scope.get("components"))):
            out.append(("scope-deferred-form", "a deferred component needs a conclusions chapter with a deferred item"))
    if not isinstance(concl, dict) or not chapter_ok:
        return out
    comps = [c for c in _lst(scope.get("components")) if isinstance(c, dict)]
    inc = {c.get("id") for c in comps if c.get("decision") == "include"}
    exc = {c.get("id") for c in comps if c.get("decision") == "exclude"}
    must = [m for m in _lst(concl.get("must_do")) if isinstance(m, dict)]
    nd = [n for n in _lst(concl.get("not_done")) if isinstance(n, dict)]
    must_ids = {m.get("component") for m in must}
    if must_ids != inc or len(must) != len(must_ids):
        out.append(("scope-conclusions-mismatch", f"must_do components {sorted(must_ids)} != include components {sorted(inc)}"))
    else:
        want = {str(d["component"]) + "/" + str(d["id"]): d["what"] for d in deliverables(scope)}
        got = {str(m.get("component")) + "/" + str(d.get("id")): d.get("what")
               for m in must for d in _lst(m.get("deliverables")) if isinstance(d, dict)}
        if want != got:
            diff = sorted((set(want) ^ set(got)) | {k for k in want if k in got and want[k] != got[k]})
            out.append(("scope-conclusions-mismatch", "must_do deliverables differ from the include components': " + ", ".join(diff)))
    nd_ids = {n.get("component") for n in nd}
    if nd_ids != exc or len(nd) != len(nd_ids):
        out.append(("scope-conclusions-mismatch", f"not_done components {sorted(nd_ids)} != exclude components {sorted(exc)}"))
    if not nd and not str(concl.get("not_done_note") or "").strip():
        out.append(("scope-conclusions-mismatch", "not_done is empty and not_done_note is empty"))
    for n in nd:
        dep = n.get("no_dependency") if isinstance(n.get("no_dependency"), dict) else {}
        checked = [x for x in _lst(dep.get("checked")) if isinstance(x, str)]
        if set(checked) != must_ids or len(checked) != len(set(checked)):
            out.append(("scope-not-done-unchecked", f"{n.get('component')}: no_dependency.checked {sorted(checked)} != must_do components {sorted(must_ids)}"))
        elif not str(dep.get("how") or "").strip():
            out.append(("scope-not-done-unchecked", f"{n.get('component')}: no_dependency.how is empty"))
    ref = concl.get("reference") if isinstance(concl.get("reference"), dict) else {}
    used = [u for u in _lst(ref.get("used")) if isinstance(u, dict)]
    not_used = {u.get("finding") for u in _lst(ref.get("not_used")) if isinstance(u, dict)}
    findings = {f.get("id"): f for f in _lst(scope.get("reference_findings")) if isinstance(f, dict)}
    for u in used:
        f = findings.get(u.get("finding"))
        if f is None:
            out.append(("scope-reference-inconsistent", f"used finding {u.get('finding')} is not in reference_findings"))
        elif f.get("borrowable") not in ("yes", "partial"):
            out.append(("scope-reference-inconsistent", f"used finding {u.get('finding')} is not borrowable yes/partial"))
        if u.get("must_do") not in inc:
            out.append(("scope-reference-inconsistent", f"used finding {u.get('finding')}: must_do {u.get('must_do')} is not an include component"))
    used_ids = {u.get("finding") for u in used}
    for fid, f in findings.items():
        if f.get("borrowable") in ("yes", "partial") and fid not in used_ids and fid not in not_used:
            out.append(("scope-reference-inconsistent", f"borrowable finding {fid} is in neither used nor not_used"))
    prefix = "Nothing referenced - "
    concl_text = str(ref.get("conclusion") or "")
    if not used and not (concl_text.startswith(prefix) and len(concl_text[len(prefix):].strip()) >= 10):
        out.append(("scope-reference-inconsistent", f"used is empty: conclusion must start `{prefix}` plus a reason (>= 10 chars)"))
    assumed = {a.get("component") for a in _lst(concl.get("assumptions")) if isinstance(a, dict)}
    for e in (e for e in _lst(scope.get("decision_log")) if isinstance(e, dict) and e.get("by") == "auto-decide"):
        if e.get("component") not in assumed:
            out.append(("scope-assumption-unrecorded", f"auto-decide on {e.get('component')} has no conclusions.assumptions entry"))
    out += _deferred_findings(scope, concl, comps, headless=headless)
    return out


REPO_ROOT = Path(__file__).resolve().parents[2]
_FEATURE_RE = re.compile(r"^  - feature_id: (\S+)", re.M)


def _feature_ids(root: Path) -> set[str]:
    try:
        return set(_FEATURE_RE.findall((root / "docs/features/feature-registry.yaml").read_text(encoding="utf-8")))
    except OSError:
        return set()


def _property_ids(root: Path) -> set[str]:
    try:
        d = json.loads((root / "docs/features/platform-properties.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    props = d.get("properties") if isinstance(d, dict) else None
    return {p["id"] for p in props or [] if isinstance(p, dict) and isinstance(p.get("id"), str)}


def _proposal_id(p: dict) -> str:
    """Registry id of a proposal: a registry-shaped `id` (lowercase kebab, not a local P<n>), else the leading label token."""
    pid = p.get("id")
    if isinstance(pid, str) and re.fullmatch(r"[a-z][a-z0-9_.-]*", pid):
        return pid
    parts = re.split(r"[\s(]+", str(p.get("label") or "").strip(), maxsplit=1)
    return parts[0]


def _registry_findings(scope: dict, *, registry_root, lock, landed: bool) -> list[tuple[str, str]]:
    """Registry-side rules (refs, kind, proposals, lock sha)."""
    import config_candidates as cc

    root = Path(registry_root) if registry_root else REPO_ROOT
    props = _property_ids(root)
    feats = _feature_ids(root)
    roots = tuple(r for r in cc.engine_roots(root) if isinstance(r, str))
    out: list[tuple[str, str]] = []
    comps = [c for c in scope.get("components") or [] if isinstance(c, dict)]
    proposals = [p for p in scope.get("registry_proposals") or [] if isinstance(p, dict)]
    v2 = scope.get("schema") == SCHEMA_ID

    for c in comps:
        cid = c.get("id", "?")
        refs = c.get("engine_refs") if isinstance(c.get("engine_refs"), dict) else {}
        fids = [f for f in refs.get("feature_ids") or [] if isinstance(f, str)]
        pids = [f for f in refs.get("property_ids") or [] if isinstance(f, str)]
        dids = [f for f in refs.get("config_dimensions") or [] if isinstance(f, str)]  # v1 legacy, ids unchecked
        if c.get("kind") == "engine" and not fids and not pids and not dids and not any(cid in (p.get("components") or []) for p in proposals):
            out.append(("scope-engine-unregistered",
                        f"{cid} is an engine component with empty engine_refs and no registry_proposals entry"))
        out += [("scope-ref-unknown", f"{cid}: feature id {f} not in feature-registry.yaml") for f in fids if f not in feats]
        out += [("scope-ref-unknown", f"{cid}: property id {f} not in platform-properties.json") for f in pids if f not in props]
        if c.get("kind") != "engine" and roots:
            for ref in c.get("laiath_refs") or []:
                if isinstance(ref, str) and ref.replace("\\", "/").startswith(roots):
                    out.append(("scope-kind-mismatch", f"{cid} kind={c.get('kind')} but laiath_refs {ref} is engine code"))
                    break
    if v2:
        out += [("scope-schema", f"registry_proposals {p.get('id')}: kind config_dimension is a v1 kind; use property")
                for p in proposals if p.get("kind") == "config_dimension"]
    if landed:
        for p in proposals:
            known = feats if p.get("kind") == "feature" else props
            rid = _proposal_id(p)
            if rid not in known:
                out.append(("registry-proposal-unlanded", f"{p.get('id')} ({p.get('kind')} {p.get('label')!r}) id {rid!r} is not in its registry"))
    if lock:
        try:
            repos = json.loads(Path(lock).read_text(encoding="utf-8")).get("repos") or []
        except (OSError, ValueError, AttributeError):
            repos = None
        if repos is not None:
            by = {r.get("id"): r for r in repos if isinstance(r, dict)}
            for e in scope.get("reference_engines") or []:
                if not isinstance(e, dict):
                    continue
                r = by.get(e.get("repo"))
                if r is None or r.get("sha") != e.get("sha") or (e.get("path") and e.get("path") != r.get("path")):
                    out.append(("scope-ref-sha", f"reference_engines {e.get('repo')} sha/path differs from the lock"))
    return out


def _searched_findings(c: dict, rr: dict, *, task_dir, lock) -> list[tuple[str, str]]:
    """C-SEARCH (b): `none-found` / engine `not-needed` name what was searched; entries resolve in the registry and snapshot."""
    cid, status = c.get("id"), rr.get("status")
    searched = [x for x in _lst(rr.get("searched")) if isinstance(x, str)]
    out: list[tuple[str, str]] = []
    if not searched and (status == "none-found" or (status == "not-needed" and c.get("kind") == "engine")):
        out.append(("scope-ref-research-unsupported", f"{cid}: ref_research {status} has no `searched` entries"))
    try:
        reg = json.loads((Path(task_dir) / "scope" / "reference-repos.json").read_text(encoding="utf-8")).get("repos") or []
        ids = {r.get("id") for r in reg if isinstance(r, dict)}
    except (OSError, ValueError, AttributeError):
        ids = None
    lock = lock or os.environ.get("LAIATH_REF_REPOS_LOCK")
    snaps: dict = {}
    if lock:
        try:
            env = os.environ.get("LAIATH_REF_REPOS_DIR")
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            try:
                import ref_repos
            finally:
                sys.path.pop(0)
            cache = Path(env or ref_repos.default_cache())
            for r in json.loads(Path(lock).read_text(encoding="utf-8")).get("repos") or []:
                if isinstance(r, dict) and r.get("path"):
                    cands = ([Path(env) / r["path"]] if env else []) + [Path(lock).parent / r["path"], cache / r["path"]]
                    hit = next((c_ for c_ in cands if c_.is_dir()), None)
                    if hit:
                        snaps[r.get("id")] = hit
        except (OSError, ValueError, AttributeError, KeyError, TypeError):
            snaps = {}
    for x in searched:
        rid, _, path = x.partition(":")
        if not path:
            out.append(("scope-ref-research-unsupported", f"{cid}: searched entry {x!r} is not <repo id>:<path>"))
        elif ids is not None and rid not in ids:
            out.append(("scope-ref-research-unsupported", f"{cid}: searched repo {rid!r} is not in the task pin scope/reference-repos.json"))
        elif rid in snaps and snaps[rid].is_dir():
            tgt = snaps[rid] / path
            if not (tgt.is_dir() if path.endswith("/") else tgt.exists()):
                out.append(("scope-ref-research-unsupported", f"{cid}: searched path {x} is not in the snapshot"))
    return out


def validate(task_dir, *, gate: bool = False, headless: bool = False, landed: bool = False,
             lock=None, registry_root=None, strict: bool = False) -> list[tuple[str, str]]:
    task_dir = Path(task_dir)
    sp = scope_path(task_dir)
    try:
        scope = json.loads(sp.read_text(encoding="utf-8"))
    except OSError:
        return [("scope-json-invalid", f"{sp} is missing")]
    except ValueError as e:
        return [("scope-json-invalid", f"{sp} is not valid JSON: {e}")]
    if not isinstance(scope, dict):
        return [("scope-json-invalid", f"{sp} top level is not an object")]

    out: list[tuple[str, str]] = []
    msgs: list[str] = []
    _check(scope, SCHEMA, "", msgs)
    _forbidden_keys(scope, "", msgs)
    out += [("scope-schema", m) for m in msgs]
    if msgs:
        # structure is unreliable; id/line rules below tolerate bad shapes but skip on top-level damage
        if not isinstance(scope.get("components"), list) or not _nested_ok(scope):
            return out

    seen, dup = set(), set()
    for i in _iter_ids(scope):
        if i in seen:
            dup.add(i)
        seen.add(i)
    out += [("scope-duplicate-id", f"id {i} occurs more than once") for i in sorted(dup, key=str)]

    # source document: prd.md, else scope/request.md (task without a prd)
    prd_path = task_dir / "prd.md"
    if not prd_path.exists() and (task_dir / "scope" / "request.md").exists():
        prd_path = task_dir / "scope" / "request.md"
    try:
        prd_bytes = prd_path.read_bytes()
    except OSError:
        prd_bytes = None
    plines: list[str] = []
    if prd_bytes is None:
        out.append(("scope-stale-prd", f"{prd_path} is missing"))
    else:
        if hashlib.sha256(prd_bytes).hexdigest() != scope.get("prd_sha256"):
            out.append(("scope-stale-prd", "prd_sha256 does not match prd.md (prd changed after scope: re-spawn scope)"))
        plines = prd_bytes.decode("utf-8", errors="replace").splitlines()
        if prd_path.name == "request.md":
            try:
                title = json.loads((task_dir / "task.json").read_text(encoding="utf-8")).get("title")
            except (OSError, ValueError, AttributeError):
                title = None
            if isinstance(title, str) and (not plines or plines[0].strip() != f"# {title}".strip()):
                out.append(("scope-request-title", f"scope/request.md line 1 must be '# {title}' (task.json title)"))

    def quote_ok(src, where: str) -> None:
        if not isinstance(src, dict):
            return
        rng = _range(src.get("lines"))
        if rng is None or not isinstance(src.get("quote"), str) or not plines:
            return
        a, b = rng
        if a < 1 or b < a or b > len(plines):
            out.append(("scope-quote-mismatch", f"{where}: lines {src.get('lines')} outside prd.md (1-{len(plines)})"))
        elif _norm_quote(src["quote"]) not in _norm_quote("\n".join(plines[a - 1:b])):
            out.append(("scope-quote-mismatch", f"{where}: quote is not in prd.md:{a}-{b}"))

    concl_nd = scope.get("conclusions")
    for n in (_lst(concl_nd.get("not_done")) if isinstance(concl_nd, dict) else []):
        if not isinstance(n, dict):
            continue
        if not str(n.get("reason") or "").strip():
            out.append(("scope-conclusions-mismatch", f"{n.get('component')}: not_done reason is empty"))
        pr = n.get("prd")
        ls = pr.get("lines") if isinstance(pr, dict) else None
        if isinstance(ls, list) and ls and all(isinstance(i, int) and not isinstance(i, bool) for i in ls):
            quote_ok({"lines": f"{min(ls)}-{max(ls)}", "quote": pr.get("quote")}, f"not_done {n.get('component')} prd")

    cited: set[int] = set()
    for c in scope.get("components") or []:
        if not isinstance(c, dict):
            continue
        cid = c.get("id", "?")
        for s in c.get("source") or []:
            quote_ok(s, f"{cid} source")
            rng = _range(s.get("lines")) if isinstance(s, dict) else None
            if rng:
                cited.update(range(rng[0], rng[1] + 1))
        for d in c.get("deliverables") or []:
            if isinstance(d, dict):
                ds = d.get("source")
                quote_ok(ds, f"{cid}/{d.get('id', '?')} source")
                rng = _range(ds.get("lines")) if isinstance(ds, dict) else None
                if rng:
                    cited.update(range(rng[0], rng[1] + 1))
        if c.get("decision") == "include" and not c.get("deliverables"):
            out.append(("scope-deliverable-missing", f"{cid} is include but has no deliverables"))
    for n in scope.get("non_requirement_lines") or []:
        rng = _range(n.get("lines")) if isinstance(n, dict) else None
        if rng:
            cited.update(range(rng[0], rng[1] + 1))
    for i, ln in enumerate(plines, 1):
        if ln.strip() and i not in cited:
            out.append(("scope-line-unaccounted", f"prd.md:{i} is in no component source and no non_requirement_lines: "
                        + ln.strip()[:60]))

    found = {f.get("component") for f in scope.get("reference_findings") or [] if isinstance(f, dict)}
    for c in scope.get("components") or []:
        rr = c.get("ref_research") if isinstance(c, dict) else None
        if not isinstance(rr, dict):
            continue
        if rr.get("status") == "done":
            if c.get("id") not in found:
                out.append(("scope-ref-research-unsupported", f"{c.get('id')}: ref_research done but no reference_findings entry"))
        elif not str(rr.get("reason") or "").strip():
            out.append(("scope-ref-research-unsupported", f"{c.get('id')}: ref_research {rr.get('status')} has an empty reason"))
        out += _searched_findings(c, rr, task_dir=task_dir, lock=lock)

    out += _title_findings(scope, plines)
    out += _dependency_findings(scope, plines)
    out += _conclusions_findings(scope, task_dir, headless=headless,
                                 chapter_ok=not any(m.startswith("conclusions") for m in msgs))
    if isinstance(scope.get("capabilities"), list):  # legacy scopes without the table are not checked
        try:
            graph = json.loads((REPO_ROOT / "docs" / "architecture" / "capability-graph.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            graph = {}
        try:
            req_lines = (task_dir / "scope" / "request.md").read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            req_lines = None
        out += capability_findings(scope.get("capabilities"), scope.get("platforms"), scope.get("roadmap"),
                                   plines or None, graph, req_lines)
        if _model_cap_trigger(scope, task_dir):
            out += _roadmap_deviation_findings(scope, task_dir, graph)
            if _created_after(task_dir, ROADMAP_RULES_SINCE):
                # an absent prd.md / request.md cannot hold the user's request: not found, never skipped
                out += _optin_findings(scope, graph, plines or [], req_lines or [])
            if _created_after(task_dir, SPEC_METHOD_SINCE):
                out += _spec_method_findings(scope, graph)
            if strict:
                out += _fit_findings(scope, task_dir, graph)
                out += _device_findings(scope, task_dir)
    out += path_findings(scope, task_dir)
    out += _platform_input_findings(task_dir, scope.get("platforms"))
    if "request_map" in scope:  # optional: an absent map is never a finding
        out += request_map_findings(scope, plines)

    if isinstance(scope.get("user_tests"), dict):
        try:
            import acceptance_catalog
            import task_types
            heavy = not task_types.is_light(task_types.task_type(task_dir))
        except ImportError:  # task_types unavailable: untyped = heavy
            import acceptance_catalog
            heavy = True
        try:
            ut_req = (task_dir / "scope" / "request.md").read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            ut_req = None
        out += acceptance_catalog.user_tests_findings(scope["user_tests"], plines or None, ut_req, heavy)

    comps = [c for c in scope.get("components") or [] if isinstance(c, dict)]
    if gate:
        out += [("scope-gate-needs-user", f"{c.get('id')} is needs-user") for c in comps if c.get("decision") == "needs-user"]
        out += [("scope-gate-blocking-question", f"{q.get('id')} is a blocking open question")
                for q in scope.get("open_questions") or [] if isinstance(q, dict) and q.get("blocking")]
    if headless:
        out += [("scope-needs-user-headless", f"{c.get('id')} is needs-user in a headless run") for c in comps
                if c.get("decision") == "needs-user"]

    if created_after_gguf_stage(task_dir):
        if gguf_task(task_dir):
            out += [("scope-gguf-uncited", m) for m in gguf_citation_findings(task_dir, scope)]
        elif "gguf_analysis" not in scope:
            out.append(("scope-gguf-uncited", "decide gguf_analysis: write \"none\" (no GGUF involved) or "
                        f"\"{GGUF_ANALYSIS_FILE}\" (an ME task or an FE that loads its own weights)"))

    out += _seal_findings(scope, task_dir)
    out += _registry_findings(scope, registry_root=registry_root, lock=lock, landed=landed)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task_dir", nargs="?")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--landed", action="store_true")
    ap.add_argument("--lock")
    ap.add_argument("--registry", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--print-schema", action="store_true")
    ap.add_argument("--mark", action="store_true")
    try:
        args = ap.parse_args(argv)
    except SystemExit:
        return 2
    if args.print_schema:
        v2 = copy.deepcopy(SCHEMA)
        v2["required"] = ["schema", "conclusions", "task", "prd_sha256", "revision", "produced_by", "components"]
        v2["properties"]["schema"]["enum"] = [SCHEMA_ID]
        for k in ("config_dimensions", "open_questions"):
            v2["properties"].pop(k, None)
        v2["properties"]["components"]["items"]["properties"]["engine_refs"]["properties"].pop("config_dimensions", None)
        v2["properties"]["registry_proposals"]["items"]["properties"]["kind"]["enum"] = ["feature", "property"]
        print(json.dumps(v2, indent=2))
        return 0
    if args.registry:
        print("scope_validate.py --registry is retired; use config_candidates.py --check-registry", file=sys.stderr)
        return 2
    if not args.task_dir:
        print("usage: scope_validate.py <task_dir> [--gate] [--headless] [--seal] [--landed] [--lock F] [--mark] [--json]",
              file=sys.stderr)
        return 2
    if args.mark:
        if args.gate:
            print("scope_validate.py: --mark cannot be combined with --gate", file=sys.stderr)
            return 2
        return _mark_check(args.task_dir, args.json)
    if (args.landed and not args.gate and not args.headless and not scope_path(args.task_dir).exists()
            and created_before_scope_stage(args.task_dir)):
        line = (f"scope-legacy: {args.task_dir} created at or before SCOPE_STAGE_SINCE {SCOPE_STAGE_SINCE}; "
                "no scope/scope.json expected")
        if args.json:
            print("[]")
            print(line, file=sys.stderr)
        else:
            print(line)
        return 0
    findings = validate(args.task_dir, gate=args.gate, headless=args.headless, landed=args.landed, lock=args.lock,
                         strict=args.gate or args.seal)
    if args.seal:
        findings = [f for f in findings if f[0] not in _SEAL_RULES]
        if not findings:
            return _do_seal(args.task_dir)
    if args.json:
        print(json.dumps([{"rule": r, "message": m} for r, m in findings], indent=2))
    else:
        for r, m in findings:
            print(f"{r}: {m}")
    return 1 if findings else 0


_MARK_CONFIRM_LINE = "which GGUF: main/user to confirm"
_MARK_REPO = re.compile(r"(?<![\w.-])[A-Za-z0-9_][\w.-]*/[A-Za-z0-9_][\w.-]*")
_MARK_FILE = re.compile(r"[\w.+-]+\.gguf\b", re.IGNORECASE)


def _mark_input_findings(task_dir) -> list[str]:
    """`scope/gguf-input.md` of a mark pass: candidate rows (repo id and `.gguf` file name), the proposed one, and the
    confirm line when more than one candidate remains."""
    path = Path(task_dir) / "scope" / "gguf-input.md"
    if not path.is_file():
        return [f"{path} is missing (the mark pass writes it after the stub)"]
    lines = path.read_text(encoding="utf-8").splitlines()
    candidates = set()
    for ln in lines:
        repo, name = _MARK_REPO.search(ln), _MARK_FILE.search(ln)
        if repo and name:
            candidates.add((repo.group(0).lower(), name.group(0).lower()))
    out = []
    if not candidates:
        out.append("gguf-input.md names no candidate (a line holding the repo id and the .gguf file name)")
    if not any(re.search(r"\bproposed\b", ln, re.IGNORECASE) for ln in lines):
        out.append("gguf-input.md names no proposed GGUF (a line with the word proposed)")
    if len(candidates) > 1 and not any(_MARK_CONFIRM_LINE in ln for ln in lines):
        out.append(f"gguf-input.md names {len(candidates)} candidates and lacks the line `{_MARK_CONFIRM_LINE}`")
    return out


def _mark_check(task_dir, as_json: bool) -> int:
    """`--mark`: the files a scope mark pass leaves. scope.json holds only `gguf_analysis`, with a value of the schema
    enum, and `scope/gguf-input.md` names the candidates, the proposed one and the confirm line."""
    reasons: list[str] = []
    path = scope_path(task_dir)
    if not path.is_file():
        reasons.append(f"{path} is missing")
    else:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            doc = None
            reasons.append(f"scope.json is not readable JSON ({exc})")
        if not reasons:
            allowed = SCHEMA["properties"]["gguf_analysis"]["enum"]
            if not isinstance(doc, dict):
                reasons.append("scope.json is not a JSON object")
            elif set(doc) != {"gguf_analysis"}:
                reasons.append("scope.json must hold only the key gguf_analysis, found " + ", ".join(sorted(doc)) if doc
                               else "scope.json must hold the key gguf_analysis")
            elif doc["gguf_analysis"] not in allowed:
                reasons.append(f"gguf_analysis must be one of {allowed}, found {doc['gguf_analysis']!r}")
    if not reasons:
        reasons.extend(_mark_input_findings(task_dir))
    if not reasons:
        return 0
    if as_json:
        print(json.dumps([{"rule": "scope-mark", "message": r} for r in reasons], indent=2))
    else:
        for r in reasons:
            print(f"scope-mark: {r}")
    return 1


def _do_seal(task_dir) -> int:
    """C-SEAL write decision (callers already know no non-seal finding remains)."""
    scope = json.loads(scope_path(task_dir).read_text(encoding="utf-8"))
    digest = scope_authored_digest(scope)
    rev = scope.get("revision")
    seal, err = _read_seal(task_dir)
    if err or (seal is not None and not isinstance(seal.get("revision"), int)):
        why = err or "revision is not an int"
        print(f"SEAL-REFUSED: seal file unreadable or malformed ({why}); delete scope/scope.seal.json to re-seal")
        return 1
    srev = seal.get("revision") if seal else None
    if seal is not None and isinstance(srev, int) and isinstance(rev, int) and srev >= rev:
        if srev == rev and seal.get("digest") == digest:
            print(f"SEALED {digest[:12]}")
            return 0
        print(f"SEAL-REFUSED: scope-authored content changed without a revision bump (seal revision {srev})")
        return 1
    seal_path(task_dir).write_text(
        json.dumps({"schema": SEAL_SCHEMA_ID, "revision": rev, "digest": digest}, indent=2) + "\n", encoding="utf-8")
    print(f"SEALED {digest[:12]}")
    return 0


if __name__ == "__main__":
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
