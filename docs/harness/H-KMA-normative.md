---
type: hld_normative
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# H-KMA Normative Spine (Schemas + Anti-Patterns)

> Normative spine of `HLD-2026-KMS-002` (Harness-Centric Knowledge Management
> Architecture). This file carries the JSON metadata block (§0), the schemas (§5)
> and the anti-pattern list (§8). Narrative chapters (executive summary, design
> principles, taxonomy, topology, migration plan, closing note) live outside the
> agent-loaded `docs/` tree — they are human-facing and NOT loaded into agent
> context.
>
> Per H-KMA HLD-2026-KMS-002 Stage 2 G-6-C decision, this split keeps the
> ambient-loadable normative surface schema-only (no narrative) while preserving
> full narrative for human readers. Current spine: §0 metadata + §5 (6 schemas)
> + §8 (12 anti-patterns) + §8.x (G-9 EXEMPT carve-outs).

```json
{
  "$schema": "schemas/hld.v2.json",
  "document_id": "HLD-2026-KMS-002",
  "title": "Harness-Centric Knowledge Management Architecture",
  "supersedes": "HLD-2026-KMS-001",
  "domain": "Knowledge Engineering for Autonomous Harnesses & Code-Generation Agents",
  "applies_to_layers": ["engine_runtime", "operator_kernel", "scheduler", "allocator", "extension_surface"],
  "target_agent_capabilities": [
    "context_bounded_retrieval",
    "autonomous_harness_synthesis",
    "deterministic_build_and_execution",
    "structured_invariant_translation",
    "drift_detection_via_anchors"
  ],
  "authority_policy_default": "GOLDEN_REF",
  "status": "CANONICAL"
}
```

---

## 5. Machine-Readable Specifications (JSON Sections)

The following JSON blocks are normative. Claude Code and any conforming Harness MUST parse specs according to these schemas. Field names are stable; addition is allowed, renaming is breaking.

### 5.1 Module Spec Skeleton

Stage 3 (planned; no `<module>/.harness_env/` directory exists in the repository yet): each `<module>/.harness_env/spec.md` MUST contain a fenced ```json block conforming to:

```json
{
  "$schema": "schemas/module-spec.v1.json",
  "spec_id": "SPEC-<MODULE>-<NNN>",
  "module_path": "src/<role>/<name>/",
  "lifecycle": "CANONICAL",
  "authority_policy": "GOLDEN_REF",
  "role": "Operator",
  "scope_tag": "LOCAL",
  "abstract_definition": {
    "state_machine": {
      "states": ["UNINITIALIZED", "READY", "ACTIVE", "ERROR"],
      "transitions": [
        {"from": "UNINITIALIZED", "to": "READY", "trigger": "initialize"},
        {"from": "READY",         "to": "ACTIVE", "trigger": "invoke"},
        {"from": "ACTIVE",        "to": "READY",  "trigger": "complete"},
        {"from": "*",             "to": "ERROR",  "trigger": "invariant_violation"}
      ]
    },
    "input_domain": {
      "rank": {"min": 2, "max": 4},
      "dtypes_allowed": ["fp32", "fp16", "bf16", "fp8_e4m3"],
      "layout_constraints": ["contiguous_along_last_axis"]
    },
    "predicates": [
      { "kind": "state_implies",
        "if":   {"state": "ACTIVE"},
        "then": {"resource": "working_memory", "op": ">=", "value_expr": "input_size * dtype_bytes"} },
      { "kind": "range_constraint",
        "target": "input.shape[-1]",
        "op": "in_range",
        "range": [1, 1048576] },
      { "kind": "algebraic_property",
        "property": "associativity",
        "operator": "reduction",
        "axis": "-1" },
      { "kind": "resource_budget",
        "resource": "peak_memory",
        "op": "<=",
        "value_expr": "device_total_memory * 0.85" }
    ],
    "error_boundaries": {
      "on_invalid_input":   "RAISE_RECOVERABLE_ERROR",
      "on_resource_exhaust":"FAIL_SAFE_TERMINATE",
      "on_oracle_mismatch": "FAIL_AND_REPORT"
    }
  },
  "spec_binding": {
    "resolution_strategy": "search_predicates",
    "bindings": [
      { "abstract": "Operator.invoke_entry",
        "search":   {"kind": "ast_pattern", "pattern": "function_with_capability_tag(\"operator_entry\")"} },
      { "abstract": "Operator.state",
        "search":   {"kind": "symbol_regex", "regex": "(?i)\\bstate\\b"} }
    ],
    "rebind_on": "drift_event"
  },
  "drift_anchors": [
    {"kind": "symbol_existence", "abstract": "Operator.invoke_entry", "must_resolve_to_at_least": 1},
    {"kind": "state_reachability", "states": ["READY", "ACTIVE"], "via": "oracle_probe"},
    {"kind": "invariant_satisfaction", "predicate_id": "all", "corpus": "latest_probe_corpus"}
  ],
  "requires_contracts": [
    {"contract_id": "CTR-ALLOC-MEMORY-V1", "sha256": "<hash>"}
  ]
}
```

### 5.2 Feature Spec Schema (frozen contract)

This is the minimal Feature schema. A Feature is anything cross-cutting that an Operator/Executor exposes through an Extension Surface.

```json
{
  "$schema": "schemas/feature-spec.v1.json",
  "feature_id": "FEAT-<DOMAIN>-<NAME>",
  "owning_module": "src/<role>/<name>/",
  "abstract_role": "Sampler | Operator | Scheduler | ...",
  "intent": "<one-sentence purpose, no vendor terms>",
  "extension_surface": {
    "registers_into": "abstract:ExtensionRegistry",
    "registration_predicate": {"capability_tag": "<tag>"}
  },
  "behavioral_contract": {
    "preconditions":  ["<typed predicate>"],
    "postconditions": ["<typed predicate>"],
    "invariants":     ["<typed predicate>"]
  },
  "oracle_reference": "oracle/<name>.spec.md",
  "performance_envelope": {
    "metric": "<abstract metric>",
    "constraint": {"op": ">=", "value_expr": "baseline * 0.95"},
    "valid_while": "device_capability_class >= CLASS_B"
  },
  "authority_policy": "GOLDEN_REF",
  "lifecycle": "CANONICAL"
}
```

### 5.3 Environment Manifest

`<module>/.harness_env/env.json` declares what Harness needs to deterministically build and run the harness target. **Build steps are abstract directives, not shell commands**.

```json
{
  "$schema": "schemas/env.v1.json",
  "build_manifest": {
    "language_family": "abstract",
    "build_directives": [
      {"step": "resolve_toolchain", "min_version": "<abstract>"},
      {"step": "produce_artifact",  "artifact": "harness_target"}
    ]
  },
  "capability_prerequisites": [
    {"capability": "device_class",        "op": ">=", "value": "CLASS_B"},
    {"capability": "shared_memory_bytes", "op": ">=", "value": 49152}
  ],
  "isolation": {
    "runner": "ephemeral",
    "no_network_egress": true
  }
}
```

### 5.4 Boundary Contract

```json
{
  "$schema": "schemas/contract.v1.json",
  "contract_id": "CTR-<PRODUCER>-<NAME>-V<n>",
  "producer_module": "src/<producer>/",
  "consumer_role":   "any consumer satisfying:",
  "consumer_predicate": {"capability_tag": "<tag>"},
  "obligations": {
    "producer_guarantees": ["<typed predicate>"],
    "consumer_must_satisfy": ["<typed predicate>"]
  },
  "lifecycle": "CANONICAL",
  "authority_policy": "GOLDEN_REF"
}
```

### 5.5 Typed Predicate Grammar (closed set)

Predicates are not free-form strings. The full normative kinds:

```json
{
  "predicate_kinds": [
    "state_implies",
    "range_constraint",
    "set_membership",
    "axis_property",
    "algebraic_property",
    "resource_budget",
    "numerical_tolerance",
    "temporal_ordering",
    "capability_requirement"
  ]
}
```

Each kind has a fixed field shape. Any new predicate kind requires a CANONICAL update to this HLD; agents will refuse unknown kinds.

### 5.6 Agent Ingestion Policy (loaded into every agent session)

```json
{
  "$schema": "schemas/ingestion-policy.v1.json",
  "load_only_lifecycle": ["CANONICAL"],
  "scope_visibility": {
    "agent_task_in_module": "<module>",
    "must_load": [
      "<module>/.harness_env/**",
      "ancestor SYSTEM_INVARIANT atoms only"
    ],
    "must_not_load": [
      "any sibling module's .harness_env/** unless referenced by content-hash contract",
      "any DRAFT or DEPRECATED atom"
    ]
  },
  "on_unknown_predicate_kind": "REFUSE_AND_REPORT",
  "on_missing_authority_policy": "REFUSE_AND_REPORT"
}
```

---

## 6. Naming Convention & Discovery

> Added in H-KMA Stage 2b (follow-ups of an earlier review). Pre-documents Stage 3
> per-module `.harness_env/` migration so authors and agents know which tier
> a new doc claims and how an agent finds an existing doc.

### 6.1 Naming Rule (filename / `id:` / `spec_id:`)

**Filename rule** (typed-template per directory; descriptive-only, NOT a
prescriptive binding to module artifacts — anti-pattern #4 carve-out per
§8.x):

| Directory | Template | Example |
|---|---|---|
| `docs/features/` | `<feature-name>.md` (matches `feature_id:`) | `radix-attention.md` |
| `docs/architecture/` | `<claim-slug>.md` | `authoritative-architecture.md` |
| `docs/harness/` | `<harness-component>.md`; HLDs use `H-<XXX>-<name>.md` | `H-KMA-normative.md` |
| `docs/external/` | `<topic>.md` | (not created yet; external framework references) |
| `docs/contracts/` (Stage 3) | `CTR-<PRODUCER>-<NAME>-V<n>.md` | `CTR-ALLOC-MEMORY-V1.md` (hypothetical; no contract exists yet) |

**Closed vocabularies** for `docs/models/<model>/roofline/*.md` (extend as new models / quants / doctypes land — extension goes via amendment to this §6.1):
- `<model>`: `qwen36-35b-a3b`, `qwen35-9b`, `gemma4`, `gemma-4-e4b`, `minicpm-o-4_5`.
- `<quant>`: `q4km`, `q5km`, `q4_0`, `q6k`, `q8k`, `ud-q4km`, `turboquant`.
- `<wl-context>` (optional): `per-wl`, `128k-3session`, `mtp`, `dflash`, `dflash-ddtree`, `dense`, `multimodal`.
- `<doctype>`: `roofline` (plus future: `latency`, `throughput`, `profile`).

**`id:` rule (mechanical)**: `id: <filename minus .md>`. Lintable; codifies de-facto Stage 2a status quo.

**`spec_id:` rule (K-NNN scheme retired)**:

- **Legacy form `K-NNN-<slug>`** is RETIRED. No new `K-NNN` numbers are allocated, including for collision resolution — a genuine ID collision is resolved by de-numbering both docs to their slug form and flagging the historical collision in prose, not by minting a new number. Existing docs' `spec_id:` values were migrated to slug form (`spec_id: <slug>`); any surviving bare `K-NNN` in prose is a citation to be resolved to a live path or annotated as deleted, never a live resolver key.
- **HLD §5.1 form `SPEC-<MODULE>-<NNN>`** is reserved for Stage 3 per-module `<module>/.harness_env/spec.md` files. It is allowed-not-required on new `docs/` docs.
- **Implicit-default Tier-C types** (everything not in the spec/arch set) have no `spec_id:` requirement; the field is OMITTED on report/reference/template/narrative/feature_spec/manifesto/hld_normative/convention docs.

**Title-alignment principle (Stage 2b)**: filename slug and the document's H1 title MUST cover the same discriminators. If H1 says "Qwen3.6-35B-A3B Q4_K_M Per-WL Roofline Ceilings", the filename MUST carry all three discriminators `<qwen36-35b-a3b>-<q4km>-<per-wl>-roofline`. Missing discriminators in filenames cause cross-doc confusion (the original `q4km-roofline.md` outlier that motivated Stage 2b).

#### 6.1.1 `wl_context:` frontmatter field (Stage 2c — H-KMA Stage 2 G-2C-01 decision)

Roofline reports under `docs/models/<model>/roofline/*.md` MAY carry a `wl_context:` frontmatter field whose value MUST be drawn from the closed `<wl-context>` vocabulary enumerated in §6.1 above (`per-wl`, `mtp`, `128k-3session`, `dflash`, `dflash-ddtree`, `dense`, `multimodal`). This is the discriminator used by the harness roofline-block reader to disambiguate roofline reports that share the same `(model_id, quant)` pair but characterize different workload-shape configurations (e.g., three Q5KM reports for Qwen3.6-35B-A3B: `per-wl`, `128k-3session`, `dflash-ddtree`).

Baseline JSON consumers MAY carry a corresponding optional top-level key `roofline_wl_context: "<value>"`. Backward-compat default: omitting the key on the baseline JSON resolves to `wl_context=None` at the parser call site, which matches a report regardless of its `wl_context:` frontmatter value — preserves Stage 2b behavior for the canonical Q4_K_M baseline JSON that pre-dates this field.

Three orthogonal discriminator axes are enforced at the parser level: `model_id` (architecture / weight identity), `quant` (weight quantization format), `wl_context` (workload-shape configuration). The closed vocabulary follows §5.5's predicate-grammar rationale: any new value requires an amendment to this §6.1 (mirror Stage 2b §8.x extension precedent). The parser does NOT enforce `wl_context` value validity beyond syntactic match — adding an unrecognized value to a report's frontmatter yields a report that no baseline JSON's `roofline_wl_context:` will ever match. Anti-pattern #3 (string invariants) still applies: free-form values defeat the discovery + ingestion contract.

### 6.2 Discovery Convention

#### 6.2.1 Tier semantics (normative — pre-documents Stage 3 split)

Every `docs/**/*.md` MUST classify into exactly one of three tiers. The classifier `.harness/scripts/check_doc_tier_classification.py` enforces this at CI time; the PreToolUse hook `.claude/hooks/check-doc-tier.py` auto-writes the tier marker into frontmatter via rule-based inference at edit time.

**Tier A — `SYSTEM_INVARIANT` (ambient-loaded)**

Every agent session loads these per HLD §5.6 `must_load` ambient-context. Cross-module invariants only — content MUST be true-invariant, not descriptive-of-current-state.

- Marker: frontmatter `scope_tag: SYSTEM_INVARIANT`.
- Examples: `docs/architecture/authoritative-architecture.md` §6 invariants extracted as atoms (Stage 3), HLD §5 schemas, HLD §8 anti-patterns, manifesto, hook contracts.
- Future-doc decision: if the content is "this property MUST hold across every module forever" and the property is fully captured in this doc, claim Tier-A. Otherwise default to Tier-C.

**Tier B — `boundary_contract` (loaded by content-hash from module specs)**

Cross-module interface contracts. NOT ambient-loaded — loaded only when a module spec's `requires_contracts: [{contract_id, sha256}]` array names it. Per HLD §5.4.

- Marker: frontmatter `type: boundary_contract` + `contract_id: CTR-<PRODUCER>-<NAME>-V<n>` + at least one inbound `requires_contracts:` reference from a module spec.
- Examples (Stage 3): none yet; `docs/contracts/` does not exist. A contract would be named like `CTR-ALLOC-MEMORY-V1.md` (hypothetical).
- Future-doc decision: if the content is a contract obligation between a producer module and any consumer satisfying a capability predicate, claim Tier-B. The contract MUST live under `docs/contracts/` and carry a `contract_id`.

**Tier C — auxiliary global (on-demand discovery)**

Implicit-default: any doc with a valid frontmatter `type:` that is NOT `boundary_contract` is Tier-C. NOT ambient-loaded; cost is paid only when an agent explicitly discovers it via one of the §6.2.2 mechanisms.

- Marker: any `type:` value (recommended set: `report`, `reference`, `template`, `narrative`, `feature_spec`, `spec`, `arch_decision`, `environment`, `hld_normative`, `manifesto`, `convention`, `roadmap_item`).
- Examples: roofline reports, ADRs, feature specs, manifestos, test-catalog references.
- Future-doc decision: default tier. If your doc isn't Tier-A or Tier-B, it's Tier-C.

**ORPHAN handling**: a doc with no `type:` and no `scope_tag:` is an ORPHAN. The PreToolUse hook (`.claude/hooks/check-doc-tier.py`) infers and auto-writes a tier marker via deterministic rules (content signal > filename pattern > directory rule); the CI classifier (`--strict`) fails the PR if any orphan remains.

#### 6.2.2 Discovery mechanisms

Five mechanisms coexist. Each agent invocation pattern uses the most-deterministic mechanism available; `grep`/`Glob` fallback is last resort.

| # | Mechanism | Applies-to tier | When used |
|---|---|---|---|
| 1 | **Skill manifest** — `.harness/INDEX.md` → skill YAML `knowledge: [<slug-path>]` → file paths | Tier-A + Tier-C (spec/arch_decision docs) | Agent invokes a skill from `.harness/skills/definitions/`. Most deterministic — explicit declared dependencies. |
| 2 | **Task-jsonl context injection** — `.laiath/tasks/<task>/{implement,check,debug}.jsonl` → `.claude/hooks/inject-subagent-context.py` injects at subagent spawn | Any tier (whatever the task author lists) | Agent is spawned as `implement` / `check` / `debug` subagent for an active task. Deterministic per-task. |
| 3 | **Directory + §6.1 filename rule** — agent navigates `docs/<role>/<slug>.md` by topic | Tier-C primarily | Ad-hoc exploration with known topic-class (e.g., "find the roofline report for Qwen3.6-35B-A3B Q4_K_M" → `docs/models/qwen3.6-35b-a3b/roofline/Qwen36_35B_A3B_MTP_Roofline_Analysis.md`). |
| 4 | **Bare-citation resolution** — a legacy `K-NNN` reference (retired) is found in prose/comments elsewhere and must be traced via git history to its live successor path or confirmed-deleted status | Tier-A + Tier-C | An existing bare K-NNN citation is encountered and the agent needs to resolve it to a live path. |
| 5 | **`grep` / `Glob` fallback** — keyword search over `docs/` | All tiers | Genuinely ad-hoc with no prior knowledge of topic or directory. Last resort. |

**Stage 3 transition note**: when per-module `.harness_env/` directories land, mechanism 3 (directory + filename) contracts to "load `<module>/.harness_env/**` for in-module tasks + Tier-B boundary contracts for cross-module reads". Tier-C global remains as the auxiliary catch-all. The five-mechanism vocabulary stays stable through the transition.

---

## 7. Reserved

(Pre-allocated for Stage 3 §7 — per-module `.harness_env/` schema deltas.)

---

## 8. Anti-Patterns (Forbidden Constructions)

The following are **rejected** during human review and (where possible) mechanically refused by Harness ingestion:

1. **Master index resurrection.** Any file at repo root that enumerates modules, links to module specs, or builds a cross-cutting "see also" graph. *Why forbidden:* reintroduces context pollution.
2. **Vendor-named abstractions.** Any spec that mentions a specific runtime project, kernel library, hardware SKU, or product name as if it were a role. *Why forbidden:* locks the spec to one ecosystem, violates HLD-narrative §2.5.
3. **String invariants.** Free-form English in a `predicates` field (e.g., `"keys must be at least 256 bits"`). *Why forbidden:* unparseable by code-gen agents; reintroduces NLP heuristics.
4. **Hard-coded binding.** A Spec Binding that references a literal class name, file path, or symbol path. *Why forbidden:* couples spec to implementation, defeats HLD-narrative §2.3.
5. **Spec narrating source.** A spec section that paraphrases what the code does line-by-line. *Why forbidden:* agents read source directly; prose drifts.
6. **Implicit Authority Policy.** Omitting `authority_policy`. *Why forbidden:* leaves the agent unable to decide whether to fix code or update spec on conflict.
7. **Cross-module reference without contract.** A spec that says "see also module X" or imports atoms from a sibling without going through a content-hashed Boundary Contract. *Why forbidden:* reintroduces the index by another name.
8. **Eternal fixtures.** Performance baselines or regression fixtures with no `valid_while` predicate. *Why forbidden:* fixtures rot silently and poison synthesized tests.
9. **Hiding instead of deleting.** Using only `.cursorignore`/`.copilotignore`-style mechanisms to suppress legacy docs. *Why forbidden:* ignore lists are local & toolchain-specific; the legacy content still ships, still gets indexed by third-party tooling, still confuses humans. Delete the artifact.
10. **Promoting DRAFT atoms into agent context.** Loading any non-`CANONICAL` atom. *Why forbidden:* turns work-in-progress into ground truth for code generation.
11. **Mixing tutorial prose with normative spec.** Onboarding narrative in the same file as the machine block. *Why forbidden:* invites agents to treat illustrative examples as constraints. Tutorial material lives outside the agent-loaded `docs/` tree.
12. **Implementation-detail leakage in JSON.** Field values containing concrete file paths, language-specific type names, or runtime version strings beyond the declared capability grammar. *Why forbidden:* same lock-in failure mode as anti-pattern #2.
13. **Untyped / unclassified `docs/` entries.** Any file under `docs/` lacking a tier marker (no `type:`, no `scope_tag: SYSTEM_INVARIANT`). *Why forbidden:* §6.2.1 makes tier classification load-bearing for §5.6 ingestion-policy enforcement; orphans silently slip past tier filters and pollute agent context. The PreToolUse hook `.claude/hooks/check-doc-tier.py` auto-writes inferred markers; the CI gate `.harness/scripts/check_doc_tier_classification.py --strict` fails the PR on any remaining orphan.

### 8.x Anti-Pattern #4 EXEMPT list (Stage 2 G-9 decision)

Per H-KMA HLD-2026-KMS-002 Stage 2 G-9 default A, the following surfaces are
**exempt from anti-pattern #4 (hard-coded binding) prose-sweep**. They are
descriptive-of-current-state by design (HLD-narrative §2.5 generalization gate
applies only to specs that drive harness binding, not descriptive specs):

```json
{
  "antipattern_4_exempt_paths": [
    "docs/architecture/authoritative-architecture.md#3 Module Catalogue",
    "docs/architecture/authoritative-architecture.md#8 Doc Cross-References"
  ],
  "rationale": "docs/architecture/authoritative-architecture.md §3/§8 enumerate current crate layout (descriptive); project-map.overrides.md's `pattern:` fields are load-bearing input to the audit detector; fixture JSON is substituted at collector run-time."
}
```

Anti-pattern #4 sweeps (Stage 2 Step B+ / Stage 3 spec_binding work) MUST consult
this list before rewriting prose to abstract-role form.
