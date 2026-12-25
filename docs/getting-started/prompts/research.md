---
type: reference
---

# Prompt: Research Study or Design Comparison (`--workflow research`)

**Use when:** Studying a paper, surveying reference engines, or comparing design trade-offs with **zero code changes**.  
**Pipeline:** Interactive-only 6-step Research Flow (`/laiath:research-flow`: `R1 Frame` → `R2 Read` → `R3 Synthesize` → `R4 Check` → `R5 Review` → `R6 Promote`).  
**Hardware needed:** Any laptop (CPU-only; no GPU or Rust toolchain required).  
**Typical artifacts:** `.laiath/tasks/<task>/research-brief.md`, `research-report.md` (optional promotion to `docs/models/<model>/<slug>.md`).

> **Interactive only:** Research tasks require you at the keyboard to confirm the research direction (R1) and review findings (R5). They are refused in headless runs (`LAIATH_HEADLESS_GOAL=1`).

---

## What the harness will run

```text
Your research question
  │
  ├─▶ R1 Frame ──▶ research (sonnet) does quick recon
  │                ──▶ Main asks 1 question at a time, offers 2-3 directions
  │                ──▶ You confirm direction ──▶ writes research-brief.md
  │
  ├─▶ R2 Read ──▶ parallel research (sonnet) agents read papers/code/repos
  │               (each returns cited path:line or URL + quote findings)
  │
  ├─▶ R3 Synthesize ──▶ research (opus) writes research-report.md
  ├─▶ R4 Check ──▶ task-done-audit verifies citations against research-brief.md
  │                (CONDITIONAL / FAIL loops back to R3)
  ├─▶ R5 Review ──▶ Main walks through findings with you in short chunks
  │                 (you can request more sources -> R2 or rework -> R3)
  └─▶ R6 Promote (optional, only if you ask) ──▶ writes tracked report under docs/
```

---

## Copy-and-fill template

```text
--- copy from here ---
Start a research-only task (`--workflow research`, no code changes) using `/laiath:research-flow`.

Question: {{THE QUESTION YOU WANT ANSWERED OR OPTIONS TO COMPARE}}
Sources to inspect:
- {{ARXIV URL / GITHUB REPO / DOCS PATHS IN THIS REPO}}
- {{SECOND SOURCE IF ANY}}

What I want to decide afterward:
{{HOW YOU WILL USE THE FINDINGS, e.g. whether to adopt technique X for model Y}}

Out of scope:
No code edits, no testset, and do not promote to `docs/` unless I ask at the end.
--- copy to here ---
```

---

## Filled-in example

```text
Start a research-only task (`--workflow research`, no code changes) using `/laiath:research-flow`.

Question: Compare how sliding-window attention (SWA) prefix-cache reuse works in vLLM, SGLang, and LAIATH's current Gemma 4 SWA snapshot path, and identify the cleanest design for multi-turn agent workloads with long shared system prompts.

Sources to inspect:
- LAIATH codebase: `laiath/crates/laiath-engine-base/` (SWA snapshot / radix reuse) and `docs/features/radix-attention.md`
- Reference serving designs for hybrid SWA + full-attention KV caching

What I want to decide afterward:
Whether to extend LAIATH's turn-tip host snapshot ring or adopt paged window eviction for 4+ concurrent agent sessions on 32 GB unified memory.

Out of scope:
No code edits, no benchmarks, and keep the report in the task folder until I review it in R5.
```

---

## Check it yourself when done

- Read `.laiath/tasks/<task>/research-report.md` and check that every key claim has a numbered `[n]` citation under `## Sources`.
- Confirm the `## Review log` records the R4 `task-done-audit` verdict (`PASS`).
- If you want to keep the report permanently in git, reply: *"Promote this report to `docs/models/<model>/<slug>.md`."*

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
