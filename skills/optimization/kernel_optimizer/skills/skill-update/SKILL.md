---
name: skill-update
description: >
  OFFLINE meta-skill for curating the kernel_optimizer skills/ tree: distill lessons from a
  conversation (this session's history, Claude Code transcripts, memory) or from a workflow
  run (.runs/<run_id>/ dir or a .7z/.zip/.tar of one: memory/nodes, trace, agent_transcripts)
  and write them into the right skill at the right level. Triggered only by a human in a
  main window ("refer to skill-update skill"). NOT part of the kernel_optimizer workflow:
  no workflow agent reads it, and it never edits agent roles, the driver, or the harness.
---

# skill-update — distill lessons into skills/ (offline, human-triggered)

**Not loaded by the workflow.** No role file references `skills/skill-update/`; workflow
agents (director/benchmark/design/impl/verify/integration) must not read it. It is used in a
main Claude Code window when the user says "refer to skill-update skill" and hands over a
conversation or a run.

## Hard scope

- **Edit only `skills/**`.** Never touch `workflow/roles/`, `workflow/*.js`, `workflow/tools/`,
  `workflow/contracts/`, harness/orchestration files, `CLAUDE.md`, `docs/`. If a lesson is
  really about a role or the driver, write it into the report to the user as a proposal —
  do not apply it.
- **Commit, never push** (unless the user explicitly asks). If on `main`, branch first
  (`skills/<topic>`). One commit per update; message lists every touched skill.
- No secrets, tokens, internal URLs of personal forks in skill text.

## Procedure (each step expands into a reference file)

1. **Collect sources** → [`references/mining-sources.md`](references/mining-sources.md)
   - run: `tools/run_digest.py <run_dir|run.7z>` (node table, sibling groups, red flags,
     per-node design/impl/verify text, transcript→role map); then read the specific
     `trace/<step>_<agent>_output.json`, node `.cpp`, transcripts with `tools/transcript_grep.py`.
   - conversation: current context + `~/.claude/projects/<slug>/<session>.jsonl`
     (`tools/transcript_grep.py`), memory dir, the work dir's README/notes.
2. **Extract candidate lessons** → [`references/pattern-mining.md`](references/pattern-mining.md)
   - normalize each attempt to *(knob/dimension, context, effect sign, size, evidence)*;
   - sibling diffs before root diffs; sign consistency across parents/runs; counter-examples;
   - separate *method* lessons (how the cause was found) from *kernel* lessons.
3. **Grade evidence** → [`references/evidence-rules.md`](references/evidence-rules.md)
   - observation (1 node) vs rule (independently reproduced ≥2 times); every lesson carries
     the conditions it was measured under; implausible numbers are measurement problems until
     proven otherwise; superseded, not deleted; **beware local optima** (a result is
     conditional on its base — see the "Local optima" section there).
4. **Place it** → [`references/placement.md`](references/placement.md)
   - most specific level first (format/kernel sub-skill), one-line index + pointer upward,
     promotion only after reproduction in ≥2 contexts; `tools/skill_tree.sh [root] [filter]`
     to find the existing home.
5. **Write + assets** → [`references/writing-and-assets.md`](references/writing-and-assets.md)
   - match the target file's style; numbers with conditions; good code → `assets/` with
     build/run/reproduce; bad attempts → attempt log (no code); verify assets compile/run.
6. **Report and commit**: list what went where (path + 1 line each), what was *not* written
   and why (insufficient evidence / out of scope / proposal for roles), then commit.

## Checklist before committing

- [ ] every edited path is under `skills/` (`git diff --name-only`)
- [ ] each new lesson has: claim, evidence (numbers + where measured), conditions, counter-example if known
- [ ] upper-level files got at most an index line / short paragraph + pointer, not the body
- [ ] contradicted old text is marked superseded with a forward pointer, not silently rewritten
- [ ] no "X does not help" from one plateau: negative results name their base; branch bests compared
- [ ] no technical facts were assumed: every condition and number is copied from a source
- [ ] corrected a fact? every copy of the old value in the tree was found (grep) and fixed
- [ ] interrupted / crashed / unmeasured attempts were not counted as negative results
- [ ] assets build and run from their own directory (or the reason they can't is stated)
- [ ] no duplicate: searched the tree (`skill_tree.sh`, `grep -rn`) for the same lesson first
- [ ] committed on a branch, not pushed; summary given to the user

## Shape of a good update (structure only)

The body goes into the most specific skill (often a new sub-skill: `SKILL.md` index →
`references/` one topic per file → `assets/` with reproduce script); kernel-independent
method lessons go to the method skill, measured hardware numbers to the HW skill; every
upper-level skill touched gets only a one-line pointer. This skill itself contains no
technical conclusions — those belong in the target skills, with their evidence.

## Tools

| tool | use |
|---|---|
| `tools/run_digest.py <run_dir or archive> [--node N] [--full]` | one-page digest of a workflow run for mining |
| `tools/transcript_grep.py <jsonl or dir> <regex> [--role user\|assistant\|tool]` | search conversations / agent transcripts |
| `tools/skill_tree.sh [skills_root] [filter]` | every SKILL.md with size, name, description, assets/references |
