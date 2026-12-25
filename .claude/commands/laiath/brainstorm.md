---
description: "Collaborative requirements-discovery workflow that seeds prd.md, runs research-first gates, and converges on MVP scope."
---

# Brainstorm - Requirements Discovery (AI Coding Enhanced)

Guide AI through collaborative requirements discovery **before implementation**, optimized for AI coding workflows:

* **Task-first** (capture ideas immediately)
* **Action-before-asking** (reduce low-value questions)
* **Research-first** for technical choices (avoid asking users to invent options)
* **Diverge → Converge** (expand thinking, then lock MVP)

---

## When to Use

Triggered directly when the user describes a development task, especially when:

* requirements are unclear or evolving
* there are multiple valid implementation paths
* trade-offs matter (UX, reliability, maintainability, cost, performance)
* the user might not know the best options up front

---

## Core Principles (Non-negotiable)

1. **Task-first (capture early)** — Always ensure a task exists at the start so the user's ideas are recorded immediately.
2. **Action before asking** — Derive answers from repo code, docs, configs, conventions, or quick research first.
3. **One question per message** — Never overwhelm the user with a list of questions. Ask one, update PRD, repeat.
4. **Prefer concrete options** — Present 2–3 feasible, specific approaches with trade-offs.
5. **Research-first for technical choices** — Research industry conventions / similar tools / established patterns first, then propose options.
6. **Diverge → Converge** — Proactively consider future evolution, related scenarios, and failure/edge cases, then converge to an MVP with explicit out-of-scope.
7. **No meta questions** — Never ask "should I search?" or "can you paste the code?". Search/inspect directly; ask only minimal blocking questions.

---

## Step 0: Create Task + Seed PRD (ALWAYS — AI does this automatically)

Before any Q&A, **YOU (AI) create the task and write the initial PRD**:

```bash
TASK_DIR=$(python3 ./.laiath/scripts/task.py create "brainstorm: <short goal>" --slug <auto>)
python3 ./.laiath/scripts/task.py start "$TASK_DIR"
```

Seed `prd.md` immediately with `Goal`, `Task Type` (`FE | ME | BF | PO | MAINT` — see `/laiath:validation-testset`), `What I already know`, `Assumptions (temporary)`, `Open Questions`, `Requirements (evolving)`, `Acceptance Criteria (evolving)`, `Definition of Done` (including S-591 validation test set), `Out of Scope (explicit)`, and `Technical Notes`.

---

## Step 1: Auto-Context (DO THIS BEFORE ASKING QUESTIONS)

Gather context yourself before asking questions:

* **Repo inspection**: likely modules/files impacted, existing patterns/conventions/error style, configs/scripts/commands, runtime/dependency/build constraints.
* **Documentation inspection**: existing PRDs/specs/templates, command usage examples, README, ADRs.
* Record findings in `prd.md` under `What I already know` and `Technical Notes`.

---

## Step 1.5: Model-Analysis Gate (MANDATORY when task touches a specific LLM)

If the task requires reasoning about a **specific model's** architecture, memory footprint, KV cache, TTFT/TPS, kernel shapes, or hardware fit, run the LLM Roofline Analyzer skill (`S-311`: `/llm-roofline-analyzer <model_id>`) **before** Step 2:

* **Trigger conditions (any one fires):** PRD names a model; task touches kernel development, quantization, KV cache sizing, spec-decode, or MTP/MoE tuning; asks hardware fit or model slowness; modifies model-shape-dependent inference code; uses GGUF quantized weights; or requires memory offloading.
* **Procedure:**
  1. Invoke `/llm-roofline-analyzer <model_id>` with hardware (default Panther Lake: 60 TFLOPs, 135 GB/s, 32 GB), quantization, KV precision, and required workload scenario (input/output tokens).
  2. Save `{model_name}_Roofline_Analysis.md` to `.laiath/tasks/<task>/roofline-analysis.md` and link it in `prd.md` under `Technical Notes → Model Analysis`.
  3. Downstream stages (`research`, `implement`, `check`, `task-done-audit`) cite this report for offloading strategy, kernel shapes, `B_ridge`, KV layouts, and acceptance numbers.
* **Skip condition:** Model-agnostic task (generic tooling, build-system, docs) — document the skip reason in `Technical Notes`.

---

## Step 2: Classify Complexity

| Complexity   | Criteria                                               | Action                                      |
| ------------ | ------------------------------------------------------ | ------------------------------------------- |
| **Trivial**  | Single-line fix, typo, obvious change                  | Skip brainstorm, implement directly         |
| **Simple**   | Clear goal, 1–2 files, scope well-defined              | Ask 1 confirm question, then implement      |
| **Moderate** | Multiple files, some ambiguity                         | Light brainstorm (2–3 high-value questions) |
| **Complex**  | Vague goal, architectural choices, multiple approaches | Full brainstorm                             |

---

## Step 3: Question Gate (Ask ONLY high-value questions)

* **Gate A — Derivable?** Available from repo code/config, docs/specs, or quick research → **Do not ask.** Fetch, summarize, update `prd.md`.
* **Gate B — Meta/lazy?** ("Should I search?", "What does the code look like?") → **Do not ask.** Take action.
* **Gate C — Question type:** Ask **Blocking** or **Preference** only; never ask **Derivable**.

---

## Step 4: Research-first Mode (Mandatory for technical choices)

When selecting an approach, library, protocol, framework, or CLI convention (or when the user asks for best practices / cannot enumerate options):

1. Identify 2–4 comparable tools/patterns and summarize conventions.
2. Map conventions onto repo constraints and write `## Research Notes` (`What similar tools do`, `Constraints`, `Feasible approaches A/B/C`) into `prd.md`.
3. Ask **one** preference question: `"Which approach do you prefer: A / B / C (or other)?"`

---

## Steps 5–8: Diverge, Converge, Record ADR-lite & Confirm

5. **Step 5 — Expansion Sweep (DIVERGE):** Broaden across *Future evolution*, *Related scenarios*, and *Failure & edge cases* (1–2 bullets each), ask which enter MVP, and update `Requirements` / `Out of Scope`.
6. **Step 6 — Q&A Loop (CONVERGE):** One multiple-choice question per message; after each answer update `prd.md` immediately (`Open Questions` → `Requirements`, testable `Acceptance Criteria`, `Out of Scope`).
7. **Step 7 — Propose Approaches + Record Decisions (Complex tasks):** Launch `/laiath:task-force` (`brainstorm`), compare 2–3 concrete approaches, and record `## Decision (ADR-lite)` in `prd.md`.
8. **Step 8 — Final Confirmation + Implementation Plan:** Present the complete structured summary (`Goal`, `Task Type`, `Requirements`, `Acceptance Criteria`, `Definition of Done`, `Out of Scope`, `Technical Approach`, `Validation`, small-PR plan) and create child tasks if needed (`task.py create --parent`).

For message templates, ADR-lite format, final `prd.md` target structure, anti-patterns, and Task Workflow Phase 2/3 handoff, read `.claude/commands/laiath/references/brainstorm-templates.md`.

---

## Related Commands

| Command | When to Use |
|---------|-------------|
| `/laiath:finish-work` | After implementation is complete |
