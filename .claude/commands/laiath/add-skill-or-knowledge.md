---
description: "Register a new skill, knowledge article, or doc into the harness and docs architecture."
---

# Add Skill or Knowledge — Register Skill, Knowledge, or Doc into the Harness Framework

Integrate new skills, knowledge articles, or documentation into the `.harness/` + `docs/` dual-tree architecture.

## Usage

```
/laiath:add-skill-or-knowledge <type> <source>
```

- `type`: `skill` | `knowledge` | `doc`
- `source`: file path, URL, or inline description

**Examples**:
```
/laiath:add-skill-or-knowledge skill ./new-skill-draft.md
/laiath:add-skill-or-knowledge knowledge ./analysis-report.md
/laiath:add-skill-or-knowledge doc "UMA pinning behavior on Arc GPUs"
```

---

## Step 1: Determine Type and Gather Source Material `[AI]`

If `type` is not specified, infer from content:

| Content Pattern | Type |
|----------------|------|
| Has techniques, code patterns, optimization recipes, how-to | `skill` |
| Has architecture decisions, specs, analysis, reports, references | `knowledge` |
| Has env setup, build instructions, tool config | `knowledge` (environment) |

Read the source material. If it's a URL, fetch it. If it's inline, ask the user to elaborate.

---

## Step 2: Check for Duplicates `[AI]`

### For Skills
Read **both** skill indexes — `.harness/INDEX.md` (non-kernel) and
`.harness/INDEX-kernel.md` (kernel: kernel-basic/specific/toolchain) — and check
for overlapping names, domains, or K-IDs.

```bash
grep -i "<keyword>" .harness/INDEX.md .harness/INDEX-kernel.md
grep -ri "<keyword>" .harness/skills/definitions/
```

### For Knowledge
Scan existing articles under `docs/architecture/`, `docs/harness/`, `docs/features/` (reports live in `docs/models/<model>/`) and check for overlapping slugs or topics.

```bash
grep -rli "<keyword>" docs/architecture/ docs/harness/ docs/features/
```

If a duplicate or near-duplicate exists, ask user:
- **Merge** into the existing entry?
- **Replace** the existing entry?
- **Create new** alongside it?

---

## Step 3: Assign ID and Determine Placement `[AI]`

### For Skills

1. Find the next available S-ID by scanning **both** indexes (S-IDs are a single
   shared pool across the split — never allocate per-file, or you will collide):

   ```bash
   # Scan BOTH indexes AND the yaml tree — a yaml whose S-ID was never added to
   # an index is still a live allocation and must not be re-used.
   grep -rohE 'S-[0-9]+' .harness/INDEX.md .harness/INDEX-kernel.md .harness/skills/definitions/ \
     | sort -t- -k2 -n | tail -1
   ```
   Pick max+1.
2. Determine domain category (this picks the yaml's `definitions/<domain>/` dir):

| Domain | Directory | Examples |
|--------|-----------|----------|
| `kernel-basic` / `kernel-specific` / `kernel-toolchain` | `kernel-basic/` `kernel-specific/` `kernel-toolchain/` | GPU kernels, ESIMD, DPAS, GEMM, attention, build/profiling |
| `model_inference` | `inference/` | Forward pass, model architecture, memory mgmt |
| `build_system` / `testing` / `profiling` | `tooling/` | Build, test, VTune, integration |
| `meta` | `meta/` | Skill creation, model matching |

> **Which index?** Membership is by **domain**. The `kernel-basic`,
> `kernel-specific`, and `kernel-toolchain` domains are the SYCL-ESIMD
> kernel-developing skill set → register in **`.harness/INDEX-kernel.md`**
> (surfaced only via the `kernel-design-impl` agent). Every other domain →
> **`.harness/INDEX.md`** under its domain section.
>
> **Domain, not scope, decides.** Many inference/tooling skills `scope.read` the
> kernel tree `laiath/crates/laiath-kernels/` for context (e.g. `S-012
> gguf-forward-pass`, `S-022 decode-close-loop-opt`, `S-557 kv-quant-kernel-opt`)
> but are NOT kernel skills — they keep their own domain and stay in `INDEX.md`.
> The one documented exception the other way: `S-311 llm-roofline-analyzer` is
> `kernel-toolchain` by domain but is a brainstorm-phase analysis tool (empty
> scope), so it is filed under `tooling` in `INDEX.md`.

3. Choose a slug name: lowercase, hyphenated, descriptive (e.g., `xe2-esimd-gemv`)

### For Knowledge

1. Choose a slug name: lowercase, hyphenated, descriptive (e.g., `xe2-esimd-gemv-tuning`).
   The K-NNN numeric-ID scheme is retired (issue #1177) — knowledge articles are
   identified by slug/path only, never a minted number.
2. Determine category:

| Category | Directory | Examples |
|----------|-----------|----------|
| Architecture & Design | `docs/architecture/` | ADRs, design docs, codebase guides |
| Harness (code-tied) | `docs/harness/` | Hook conventions, release deps |
| Features | `docs/features/` | Feature design docs |

---

## Step 4: Create the Artifact `[AI]`

### For Skills — Create YAML manifest

Write to `.harness/skills/definitions/<domain>/<slug>.yaml`:

```yaml
---
id: S-<NNN>
name: "<slug>"
description: "<one-line description covering what the skill enables>"
domain: <domain>
scope:
  read:
    - "<glob patterns for files this skill reads>"
  write:
    - "<glob patterns for files this skill modifies>"
prerequisites:
  knowledge:
    - "<docs/<category>/<slug>.md paths this skill depends on>"
  tools:
    - "<required CLI tools or commands>"
tags:
  - <tag1>
  - <tag2>
status: active
source: "<path to the full SKILL.md content>"
---
```

**Guidelines for the manifest:**
- `description`: Must be specific and searchable — mention key techniques, data types, throughput if available
- `scope.read/write`: Use actual project glob patterns (check existing manifests for examples)
- `prerequisites.knowledge`: Link to `docs/` knowledge-article paths that this skill depends on (never a K-ID — that scheme is retired, issue #1177)
- `tags`: Use existing tags from other manifests where possible for consistency

If the source material is substantial (>50 lines of techniques/patterns), also create the full skill document at the `source` path referenced in the manifest.

### For Knowledge — Create Article

Write to `docs/<category>/<slug>.md`:

```markdown
# <Title>

> <One-line summary>

---

<Content organized with clear sections, code examples, and cross-references to related knowledge-article/skill paths>

---

## References

- Related: `docs/<category>/<slug>.md`, S-xxx
```

### For Doc (alias for Knowledge)

Same as Knowledge — `doc` is a convenience alias.

---

## Step 5: Update Index Files `[AI]`

### For Skills — Update the index (kernel → `INDEX-kernel.md`, else `INDEX.md`)

Pick the index by **domain** (Step 3): a `kernel-basic` / `kernel-specific` /
`kernel-toolchain` skill → **`.harness/INDEX-kernel.md`** (the one exception,
`S-311` roofline, goes under `tooling` in `INDEX.md`); every other domain →
**`.harness/INDEX.md`**.

1. Add a row to the appropriate `## <domain> (N)` section. All sections share the
   same 3-column format:

```markdown
| S-<NNN> | <name> | .harness/skills/definitions/<domain>/<slug>.yaml |
```

2. Bump the counters **in that same file**: the section header `## <domain> (N)`
   and the `**Total: N skills, M categories**` line (check_index.py validates both
   files' counters and will fail the push if they drift).

The YAML column is the single authoritative pointer. The yaml itself carries `name`, `description`, `scope`, `prerequisites`, `tags`, and the `source:` field pointing at the human-readable md. Agents open the yaml first.

### For Knowledge — No Index File

Per the HLD (anti-pattern #1: master index resurrection), no cross-folder
INDEX.md is created. The article is discoverable by:
- the directory it lives in (`docs/<category>/`),
- its slug in the filename,
- existing docs that cite it by path.

---

## Step 6: Cross-Link `[AI]`

Check if any existing artifacts should reference the new one:

- For new **skills**: Do any existing skills share `prerequisites.knowledge`? Should existing skills list this as related?
- For new **knowledge**: Do any existing skill manifests need this as a `prerequisites.knowledge` entry?

Report cross-link suggestions to the user but do NOT auto-modify existing files without confirmation.

---

## Step 7: Validate `[AI]`

Run these checks:

```bash
# 1. S-ID uniqueness (across BOTH indexes — S-IDs are one shared pool)
grep -ohP 'S-\d+' .harness/INDEX.md .harness/INDEX-kernel.md | sort | uniq -d    # should be empty
# Knowledge articles have no numeric ID to check for collision (K-NNN scheme retired,
# issue #1177) — check slug uniqueness by filename instead:
ls docs/architecture/ docs/harness/ docs/features/ | sort | uniq -d  # should be empty

# 2. File exists at declared path
# For skills: check that source path exists (or was just created)
# For knowledge: check that the .md file exists

# 3. YAML validity (for skills)
python3 -c "import yaml; yaml.safe_load(open('<path>'))"

# 4. INDEX <-> YAML consistency (exit 0 required)
python .harness/scripts/check_index.py
```

---

## Step 8: Report `[AI]`

```
## Integration Report

| Field | Value |
|-------|-------|
| Type | skill / knowledge |
| ID | S-xxx / (knowledge articles: slug, no numeric ID) |
| Name | ... |
| Path | ... |
| Domain/Category | ... |

### Cross-Links
- <any suggested cross-references>

### Next Steps
- [ ] Review the content for accuracy
- [ ] Commit when ready
```
