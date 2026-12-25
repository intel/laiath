---
id: release-notes-skill-deps
spec_id: release-notes-skill-deps
type: design
domain: [harness, release_notes, skill_deps]
tags: [release-notes, skill-dependency, audit, drift-detection]
status: active
audit_verdict: not_run
source:
  - .claude/commands/laiath/release-notes.md
  - .laiath/scripts/audit_release_notes_deps.py
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# Release-notes skill — dependency manifest + automated drift audit

## 1. Summary

The `/laiath:release-notes` skill (`.claude/commands/laiath/release-notes.md`)
reads from a fan-out of upstream artifacts: a retired `wl-report` skill's template, two
markdown templates, a project README, the per-(model, quant) roofline report,
the baseline JSON, the test-marker schema, and the runtime per-WL JSON files
the operator hands it at invocation time. When any of those upstream files
silently changes shape — an H2 header gets renamed, a template placeholder is
removed, a JSON schema bumps a key — the next release-notes run either
aborts mid-step or quietly produces a `—`-heavy artifact that looks fine but
hides drift. This doc is the **single source of truth** for what the skill
expects from each upstream and the audit-marker grammar that detects drift
before it lands.

The bottom of this file carries an embedded machine-readable JSON manifest
between the literal markers `<!-- DEPS-MANIFEST-START -->` and
`<!-- DEPS-MANIFEST-END -->`. The companion script
`.laiath/scripts/audit_release_notes_deps.py` parses that block and runs
every row's declared checks against the actual repo state.

## 2. Why this manifest

- The skill's old "Data source reference" table named paths but said nothing
  about which fields / headers / placeholders the skill actually consumes. A
  reader could not tell from that table whether a template edit was safe.
- Drift is silent. The skill renders `—` for any field it cannot find, which
  is the correct behavior for missing runtime data but the wrong behavior for
  upstream renames — those should fail loud.
- The audit runs as a Step 0 preflight inside the release-notes skill. A
  nonzero exit aborts the run before any external-facing artifact is written.
- The audit is also a useful pre-commit gate for anyone editing the templates,
  the baseline JSON schema, or the per-WL roofline reports.

## 3. Dependency categories

Each row carries a stable `DEP-*` ID, the upstream `path`, a short
description of what the skill feeds from it, and a human-readable summary of
the audit checks attached to that row in §6's machine-readable manifest.

### 3.1 Sibling skills + templates

| ID | Path | What it feeds | Audit markers |
|---|---|---|---|
| DEP-S-1 | ~~`.claude/commands/laiath/wl-report.md`~~ | *(Removed — the `wl-report` skill is retired; only its template DEP-S-2 remains)* | N/A |
| DEP-S-2 | `.claude/commands/laiath/wl-report-template.md` | Step 1 wl-report template; produces the WVR layout the release-notes skill reads | File exists; placeholders `{{MODEL_ID}}`, `{{CAPABILITY_MATRIX_ROWS}}`, `{{FEATURE_TRACE_ROWS}}` present |
| DEP-S-3 | `.claude/commands/laiath/release-notes-template.md` | Step 2 substitution target | File exists; placeholders `{{WHAT_IT_IS}}`, `{{INFERENCE_ENGINE_ARCH}}`, `{{TPS_ROOFLINE_MAX_PCT}}`, `{{ENABLED_SCENARIOS_COUNT}}`, `{{ENABLED_SCENARIOS_LIST}}`, `{{ENABLED_FEATURES_COUNT}}`, `{{ENABLED_FEATURES_LIST}}`, `{{MODEL_DEPLOYMENT_SUMMARY}}`, `{{MODELS_SUPPORTED}}` present; section headers `## Announcement`, `## What LAIATH is`, `## Metrics`, `#### Self-auditing state report` present |

### 3.2 Runtime data inputs

These are operator-supplied at release-notes invocation time and are
**not in the repo by default**. The audit treats them as `SKIP` when no
`sample_path` is present on the running tree, and as a real check when
the sample file exists.

| ID | Path | What it feeds | Audit markers |
|---|---|---|---|
| DEP-R-1 | `<json-dir>/_session.json` (runtime) | session.captured_at, git_branch, baseline.hw / model_id / quant | no in-repo sample_path (the WL JSONs are not kept in-repo, so the audit reports SKIP); JSON path `baseline.model_id` present |
| DEP-R-2 | `<json-dir>/WL-01.json` (runtime — representative WL JSON) | per-WL `tps_median`, `tps_max`, `analysis.roofline_ceiling_tps`, `analysis.roofline_ceiling_peak_tps`, `runtime_features.*` | no in-repo sample_path (the WL JSONs are not kept in-repo, so the audit reports SKIP); JSON path `analysis.roofline_ceiling_tps` present (the persisted `status` field was stripped in the 2026-05-16 evidence-strip task; the numeric path is the schema-drift detector going forward) |
| DEP-R-3 | `README.md` (project root) | `{{WHAT_IT_IS}}` slice from `## What LAIATH is`; `{{INFERENCE_ENGINE_ARCH}}` slice from `## The first engine` | File exists; both H2 headers present (multiline regex anchors) |

### 3.3 Knowledge / baseline docs

These docs and JSON files inform the data the skill renders into the
release-notes artifact. Schema drift here (e.g. `schema_version` bump,
field rename) corrupts the rendering without a clear error.

| ID | Path | What it feeds | Audit markers |
|---|---|---|---|
| DEP-K-4 | ~~`docs/test_markers.yaml`~~ | *(Removed — file deleted; WL-id enum vocabulary now lives only in canonical-workload-strategy and conftest.py)* | N/A |

### 3.4 Feature acceptance-test mapping

Each M1–M6 / A1–A5 row in `release-notes-template.md` carries an
acceptance-test description string in the third column. The release-notes
skill (`Step 2.4` table) computes each row's `State` cell by checking whether
the per-WL JSON data satisfies that exact acceptance test. If the template
text is reworded, the skill's mapping silently goes out of sync. These rows
check the template literal anchors.

| ID | Path | What it feeds | Audit markers |
|---|---|---|---|
| DEP-F-M1 | `.claude/commands/laiath/release-notes-template.md` | M1 KV cache acceptance test (`m1_hit_tier` / `m1_state_tier` tier codes 0/4/5/6 (0 = no reuse, 4 = GPU, 5 = host RAM, 6 = NVMe; 1-3 reserved)) | Literal `WL-08 verify: m1_hit_tier != null` present |
| DEP-F-M2 | `.claude/commands/laiath/release-notes-template.md` | M2 (Prefix-tree KV reuse) acceptance test | Literal `WL-06 cache-hit TTFT < 25 ms` present |
| DEP-F-M3 | `.claude/commands/laiath/release-notes-template.md` | M3 (Continuous batching) acceptance test | Literal `WL-07 system throughput` present |
| DEP-F-M5 | `.claude/commands/laiath/release-notes-template.md` | M5 (Speculative decoding) acceptance test | Literal `WL-04 decode` present |
| DEP-F-M6 | `.claude/commands/laiath/release-notes-template.md` | M6 (Grammar-constrained decoding) acceptance test | Literal `m6_grammar_active=true` present |
| DEP-F-A1 | `.claude/commands/laiath/release-notes-template.md` | A1 (KV cache quantization) acceptance test | Literal `WL-05 at 64 K context` present |
| DEP-F-A2 | `.claude/commands/laiath/release-notes-template.md` | A2 (Priority-aware scheduling) acceptance test | Literal `Mixed-workload P95 latency` present |
| DEP-F-A3 | `.claude/commands/laiath/release-notes-template.md` | A3 (Multi-LoRA serving) acceptance test | Literal `Per-adapter routing E2E` present |
| DEP-F-A4 | `.claude/commands/laiath/release-notes-template.md` | A4 (Session management API) acceptance test | Literal `Session hand-off API E2E` present |
| DEP-F-A5 | `.claude/commands/laiath/release-notes-template.md` | A5 (Chain-of-thought preservation) acceptance test | Literal `Reasoning-model E2E preserves thinking blocks` present |
| DEP-F-WL01 | `.claude/commands/laiath/release-notes-template.md` | WL-01 row identity (AR baseline) | Literal `\| WL-01 \| Simple Q&A (AR baseline)` present |
| DEP-F-WL04 | `.claude/commands/laiath/release-notes-template.md` | WL-04 row identity (merged thesis workload) | Literal `\| WL-04 \| Coding assistant (merged WL-04+05+07; thesis)` present |
| DEP-F-WL05 | `.claude/commands/laiath/release-notes-template.md` | WL-05 row identity (long-context) | Literal `\| WL-05 \| Long-document summarization` present |
| DEP-F-WL06 | `.claude/commands/laiath/release-notes-template.md` | WL-06 row identity (cache hit latency) | Literal `\| WL-06 \| Cache hit latency` present |
| DEP-F-WL07 | `.claude/commands/laiath/release-notes-template.md` | WL-07 row identity (parallel sessions) | Literal `\| WL-07 \| Parallel sessions` present |
| DEP-F-WL08 | `.claude/commands/laiath/release-notes-template.md` | WL-08 row identity (SSD-tier cache validation) | Literal `\| WL-08 \| SSD-tier cache validation (CI test only — no WL doc)` present |

## 4. Audit mechanism

```bash
# From the repo root:
python .laiath/scripts/audit_release_notes_deps.py

# Machine-readable output:
python .laiath/scripts/audit_release_notes_deps.py --json
```

Exit codes:

| Code | Meaning |
|---|---|
| `0` | All checks PASS (or SKIP). Skill is safe to run. |
| `1` | At least one check FAILed. Read the printed FAIL rows; either repair the upstream or update this manifest (and the doc body above) to match the new shape. |
| `2` | Manifest itself is malformed (file missing, markers absent, JSON parse error). Repair this doc before continuing. |

The script supports four check primitives:

| `type` | Required fields | Pass condition |
|---|---|---|
| `file_exists` | `path` | File exists at `repo_root/<path>` |
| `contains_literal` | `path`, `text` | Exact byte substring match (UTF-8) |
| `contains_regex` | `path`, `pattern` | `re.search(pattern, content, re.MULTILINE)` matches |
| `json_has_path` | `path`, `json_path` | File parses as JSON and dotted path resolves (list indices accepted as integer segments) |

Runtime rows carry `"runtime": true` and an optional `"sample_path"`. If
`sample_path` is unset or its file does not exist at audit time, every check
on the row reports `SKIP`. If `sample_path` exists, checks run against that
sample path. A `SKIP` does not affect exit code; missing operator-supplied
runtime data is not drift.

## 5. Maintenance

When you change any upstream file in §3 — rename a placeholder, bump a
schema, restructure a template row — also update the matching row in §6's
machine-readable block AND the human-readable summary in §3. Run the audit
locally to confirm. Add new rows by appending to the appropriate
`categories[].rows[]` list; IDs stay stable across releases so log diffing
works.

This doc covers the release-notes skill only. Other skills (`task-design-doc`,
etc.) can adopt the same pattern by adding their own
`<skill>-skill-deps.md` doc + audit script.

## 6. Machine-readable dependency manifest

The JSON block between the two HTML comment markers below is consumed by
`.laiath/scripts/audit_release_notes_deps.py`. Keep the markers literal
and the JSON strict (no comments, no trailing commas).

<!-- DEPS-MANIFEST-START -->
```json
{
  "manifest_version": 1,
  "generated_for_skill": "release-notes",
  "categories": [
    {
      "name": "Sibling skills + templates",
      "rows": [
        {
          "id": "DEP-S-1",
          "path": ".claude/commands/laiath/wl-report.md",
          "what_it_feeds": "REMOVED -- the wl-report skill is retired; only its template (DEP-S-2) remains",
          "checks": []
        },
        {
          "id": "DEP-S-2",
          "path": ".claude/commands/laiath/wl-report-template.md",
          "what_it_feeds": "Step 1 wl-report template -- produces the WVR layout the release-notes skill reads",
          "checks": [
            {"type": "file_exists", "path": ".claude/commands/laiath/wl-report-template.md"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/wl-report-template.md", "text": "{{MODEL_ID}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/wl-report-template.md", "text": "{{CAPABILITY_MATRIX_ROWS}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/wl-report-template.md", "text": "{{FEATURE_TRACE_ROWS}}"}
          ]
        },
        {
          "id": "DEP-S-3",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "Step 2 substitution target",
          "checks": [
            {"type": "file_exists", "path": ".claude/commands/laiath/release-notes-template.md"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "{{WHAT_IT_IS}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "{{INFERENCE_ENGINE_ARCH}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "{{TPS_ROOFLINE_MAX_PCT}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "{{ENABLED_SCENARIOS_COUNT}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "{{ENABLED_SCENARIOS_LIST}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "{{ENABLED_FEATURES_COUNT}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "{{ENABLED_FEATURES_LIST}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "{{MODEL_DEPLOYMENT_SUMMARY}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "{{MODELS_SUPPORTED}}"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "## Announcement"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "## What LAIATH is"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "## Metrics"},
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "#### Self-auditing state report"}
          ]
        }
      ]
    },
    {
      "name": "Runtime data inputs",
      "rows": [
        {
          "id": "DEP-R-1",
          "path": "<json-dir>/_session.json",
          "what_it_feeds": "session.captured_at, git_branch, baseline.hw/model_id/quant",
          "runtime": true,
          "checks": [
            {"type": "json_has_path", "path": "<json-dir>/_session.json", "json_path": "baseline.model_id"}
          ]
        },
        {
          "id": "DEP-R-2",
          "path": "<json-dir>/WL-01.json",
          "what_it_feeds": "per-WL tps_median, tps_max, analysis.roofline_ceiling_tps, runtime_features.*",
          "runtime": true,
          "checks": [
            {"type": "json_has_path", "path": "<json-dir>/WL-01.json", "json_path": "analysis.roofline_ceiling_tps"}
          ]
        },
        {
          "id": "DEP-R-3",
          "path": "README.md",
          "what_it_feeds": "{{WHAT_IT_IS}} and {{INFERENCE_ENGINE_ARCH}} slices from H2 sections",
          "checks": [
            {"type": "file_exists", "path": "README.md"},
            {"type": "contains_regex", "path": "README.md", "pattern": "^## What LAIATH is\\s*$"},
            {"type": "contains_regex", "path": "README.md", "pattern": "^## The first engine\\s*$"}
          ]
        }
      ]
    },
    {
      "name": "Knowledge / baseline docs",
      "rows": [
        {
          "id": "DEP-K-4",
          "path": "docs/test_markers.yaml",
          "what_it_feeds": "REMOVED — file deleted; WL-id vocabulary now only in canonical-workload-strategy + conftest.py",
          "checks": []
        }
      ]
    },
    {
      "name": "Feature acceptance-test mapping",
      "rows": [
        {
          "id": "DEP-F-M1",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "M1 (2-tier KV cache) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "WL-08 verify: m1_hit_tier != null"}
          ]
        },
        {
          "id": "DEP-F-M2",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "M2 (Prefix-tree KV reuse) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "WL-06 cache-hit TTFT < 25 ms"}
          ]
        },
        {
          "id": "DEP-F-M3",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "M3 (Continuous batching) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "WL-07 system throughput"}
          ]
        },
        {
          "id": "DEP-F-M5",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "M5 (Speculative decoding) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "WL-04 decode"}
          ]
        },
        {
          "id": "DEP-F-M6",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "M6 (Grammar-constrained decoding) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "m6_grammar_active=true"}
          ]
        },
        {
          "id": "DEP-F-A1",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "A1 (KV cache quantization) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "WL-05 at 64 K context"}
          ]
        },
        {
          "id": "DEP-F-A2",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "A2 (Priority-aware scheduling) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "Mixed-workload P95 latency"}
          ]
        },
        {
          "id": "DEP-F-A3",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "A3 (Multi-LoRA serving) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "Per-adapter routing E2E"}
          ]
        },
        {
          "id": "DEP-F-A4",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "A4 (Session management API) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "Session hand-off API E2E"}
          ]
        },
        {
          "id": "DEP-F-A5",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "A5 (Chain-of-thought preservation) acceptance test text",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "Reasoning-model E2E preserves thinking blocks"}
          ]
        },
        {
          "id": "DEP-F-WL01",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "WL-01 row identity (AR baseline) in the Status table",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "| WL-01 | Simple Q&A (AR baseline)"}
          ]
        },
        {
          "id": "DEP-F-WL04",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "WL-04 row identity (merged thesis workload) in the Status table",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "| WL-04 | Coding assistant (merged WL-04+05+07; thesis)"}
          ]
        },
        {
          "id": "DEP-F-WL05",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "WL-05 row identity (long-context) in the Status table",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "| WL-05 | Long-document summarization"}
          ]
        },
        {
          "id": "DEP-F-WL06",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "WL-06 row identity (cache hit latency) in the Status table",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "| WL-06 | Cache hit latency"}
          ]
        },
        {
          "id": "DEP-F-WL07",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "WL-07 row identity (parallel sessions) in the Status table",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "| WL-07 | Parallel sessions"}
          ]
        },
        {
          "id": "DEP-F-WL08",
          "path": ".claude/commands/laiath/release-notes-template.md",
          "what_it_feeds": "WL-08 row identity (SSD-tier cache validation) in the Status table",
          "checks": [
            {"type": "contains_literal", "path": ".claude/commands/laiath/release-notes-template.md", "text": "| WL-08 | SSD-tier cache validation (CI test only — no WL doc)"}
          ]
        }
      ]
    }
  ]
}
```
<!-- DEPS-MANIFEST-END -->
