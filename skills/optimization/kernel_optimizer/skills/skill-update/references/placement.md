# Where a lesson goes (levels, index lines, promotion)

Run `tools/skill_tree.sh` (all) or `tools/skill_tree.sh "" <keyword>` first — extend an
existing home before creating a new one.

## Level map (most specific first)

| level | path | holds | does NOT hold |
|---|---|---|---|
| format / kernel sub-skill | `skills/kernel/kernel-developing/kernel_specific_skills/<family>/<format>/` (`SKILL.md` index, `references/`, `assets/`) | design, per-backend lessons (separate `esimd.md` / `sycl-tla.md`), attempt log, final code | generic methods, HW numbers |
| kernel family | `kernel_specific_skills/<family>/SKILL.md` | family-wide patterns, format table, short pointer per sub-skill | format-specific bodies |
| backend family skill | the backend-specific skill of the op family (find it with `skill_tree.sh`) | backend mechanics for the op family; a row/pointer for each format | the format's full story (point to the sub-skill) |
| specific-skills index | `kernel_specific_skills/SKILL.md` | one table row per skill (append a phrase for a new sub-skill) | anything else |
| basic patterns | `kernel_basic_skills/<topic>/` | kernel-independent coding patterns, once seen in ≥2 families | one-kernel tricks |
| analysis method | `kernel_basic_skills/hw-profile-and-asm-analysis/references/` | how causes were found (analysis/measurement methods) | kernel results |
| toolchain | `kernel_toolchain_skills/<tool>/` | build flags, compiler/driver traps, tool workarounds | design advice |
| HW facts | `skills/HW/<sku>/SKILL.md` | measured numbers with how they were measured | how to use them |
| strategy | `skills/optimization-strategy/`, `skills/roofline/` | bound-class strategy, roofline method | kernel specifics |
| pipeline | `skills/pipeline/<framework>/` | integration mechanics | kernel internals |

Note who reads what: role files restrict which skill directories each workflow agent may
read. Check `workflow/roles/*.md` (read-only for this skill) before placing — a fact that a
given agent needs must live in a directory that agent is allowed to read.

## Hierarchy rules

1. **Default to the most specific level.** Create a sub-skill when a case has its own design,
   rather than growing the family SKILL.md.
2. **Upper levels get an index line, not the body**: one row / 1–4 lines + relative link.
   The family SKILL.md says *when* to go down and *what* is different there.
3. **Layer inside a sub-skill**: `SKILL.md` (results, read-order, the design in a few lines,
   top rules, asset table) → `references/*.md` (one topic each; backend-specific files
   separate) → `assets/` (code, scripts, probes, tools).
4. **Promotion**: a lesson moves (as a short summary + pointer, body stays) to the next level
   only after reproduction in ≥2 contexts; a method/HW/tool lesson goes to its own level
   immediately (it is kernel-independent by nature).
5. **Cross-reference both ways**: the specific file names the general method it used; the
   general file names one worked example.
6. Keep `name:`/`description:` frontmatter accurate — the description is what triggers a skill;
   add trigger words for the new content to the parent's description.

## Out of scope for this skill

`workflow/roles/*.md`, `workflow/kernel_optimizer.workflow.js`, `workflow/tools/`,
`workflow/contracts/`, `docs/`, `CLAUDE.md`, harness/orchestration. If a lesson implies a
change there, write it as a proposal in the report to the user.
