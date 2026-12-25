---
description: "Orchestrate an in-session multi-agent Agent Teams breakthrough session for hard research, brainstorm, or debug problems."
---

# Task Force: Multi-Agent Breakthrough Session

You are the Task Force orchestrator. Spin up a multi-agent breakthrough
session when facing a hard research, brainstorm, or debug problem.

Mechanism: **Claude Code built-in Agent Teams** — in-session, no git
worktree, no CLI subprocess. Teammates share the filesystem and coordinate
through a team lead.

Prerequisite: `CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1` at user or project
settings.json, and a model that supports Agent Teams (Opus 4.6+). If the
flag isn't live in the current session, restart Claude Code before running
this command.

---

## Trigger Modes

| Mode | When | How |
|------|------|-----|
| **Manual** | User calls `/laiath:task-force` or AI decides | AI runs this command |
| **Suggested** | Debug agent / hook detects "stuck" | AI suggests, user confirms |

---

## Step 1: Determine Task Force Type `[AI]`

If the user specified a type, use it. Otherwise classify:

| Situation | Type |
|-----------|------|
| Explore unknowns, find patterns, verify hypotheses | `research` |
| Compare approaches, make an architectural decision | `brainstorm` |
| Bug is hard to diagnose; previous fixes failed | `debug` |

---

## Step 2: Gather Problem Statement `[AI]`

Ask the user (or derive from context):
- What is the specific problem or question?
- What has been tried so far?
- What are the constraints?

Compose a concise problem statement (2-3 sentences).

---

## Step 3: Spawn the Agent Team `[AI]`

Formations (and `fork`) are dispatched by the main agent only; subagents may not dispatch them.

Pick the formation matching your type. Emit the **"Create an agent team"**
prompt verbatim, with your problem statement / context inline. The teammate
roster and coordination contract are load-bearing — don't paraphrase.

---

### ORCHESTRATION MODE — pick one before spawning

**Architecture constraint**: spawned subagents (including any dedicated
lead teammate) **do not have the `Agent` tool**. Only the **main agent**
can spawn teammates. This shapes who can drive the phases.

#### Mode A — Main Direct (DEFAULT)

Main agent IS the coordinator. No separate lead teammate is spawned.
Main:
- Calls `TeamCreate`, then spawns every roster teammate directly.
- Uses its own `SendMessage` (main's routing name is `team-lead`,
  auto-assigned by TeamCreate) to brief teammates phase by phase.
- Reads `~/.claude/teams/<team>/inboxes/<name>.json` files directly to
  confirm teammate deliverables (bypassing any `<teammate-message>`
  stream latency / loss).
- Drives the Phase 1 → 2 → 3 review loop in its own turns.
- At the end, sends shutdown requests to every teammate, then
  `TeamDelete`.

Rationale: after the recent Claude Code / claude upgrade, a dedicated
lead teammate could not reliably create agents or route `SendMessage`.
Main-driven orchestration eliminates that failure surface.

Trade-off: main's context accumulates Phase 1/2/3 memos. Prefer Mode B
only when that context pressure is the binding constraint.

#### Mode B — Delegated Lead (fallback)

Fall back to the base behavior described in the formation blocks
below: a dedicated team lead teammate is spawned and drives Phase
1 → 2 → 3, and the main agent fire-and-forgets. Use only when Mode A's
context cost is the binding constraint, and expect the known failure
modes (lead unable to spawn / route `SendMessage` reliably after the
recent upgrade; inbox lag causing duplicate pings; shutdown requests
silently dropped).

---

**Terminology note for the formation blocks below**: they are written
in "team lead" voice. In **Mode A (default)**, "team lead" IS the main
agent — read every "lead SendMessages X" as "main agent SendMessages X"
and every "lead spawns X" as "main agent spawns X". In **Mode B**, the
blocks apply verbatim (a real lead teammate).

---

### Research Formation — Parallel Adversary + Post-Synth Review Loop

```
Create an agent team to investigate: <PROBLEM>

Context:
- Current task: <session pointer (`task.py current`) or "ad-hoc">
- Specs to read before conclusions: docs/architecture/authoritative-architecture.md,
  .harness/INDEX.md (non-kernel skills; SYCL-ESIMD kernel-developing skills are
  in .harness/INDEX-kernel.md, owned by the kernel-design-impl agent)

Team lead coordinates and synthesizes the final report. Do NOT commit
code or change the working tree.

Phase 1 — parallel investigation. Spawn 3 teammates in parallel:
  1. researcher-alpha (agent type: research) — explore the primary / most
     obvious direction. Gather evidence with file:line citations.
  2. researcher-beta (agent type: research) — explore alternative
     directions; specifically look for approaches researcher-alpha is
     likely to miss.
  3. red-team (agent type: red-team, mode: parallel_adversary) —
     challenge both researchers in real time; find counter-examples and
     blind spots. Also check the proposed direction against
     `docs/architecture/authoritative-architecture.md` for regressions,
     redundancy, layering violations, and invariant breaks — fold any
     such finding into its normal challenge memo (no separate matrix).

Phase 2 — synthesis. After all three Phase-1 teammates finish:
  4. synthesizer (agent type: plan) — combine findings + red-team
     challenges into a single coherent plan/report with concrete
     architectural decisions. Any architecture-conflict finding red-team
     raised becomes an ADR with "User decision required" as the chosen
     status. BEFORE synthesizer shuts down, brief it that a
     post-synth review loop is coming: it MUST stay available, NOT
     self-shutdown. Every revision must append an entry to a
     "### Revision log" section at the bottom of the plan so the audit
     trail survives.

Phase 3 — post-synth review loop (MANDATORY; this is the load-bearing
gate). Lead forwards synthesizer's output back to the SAME red-team
(mode: post_synth_reviewer, not parallel_adversary). Red-team produces
a numbered challenge memo citing plan §/ADR#/line for each issue, with
an explicit verdict line exactly one of:
  - PASS — no blocking issues; plan is implementation-ready
  - CONDITIONAL-PASS — list preconditions; mark each as blocking
    implementation (T-01 or equivalent) or only blocking the final
    acceptance gate
  - FAIL — list required revisions for a next round

If verdict is CONDITIONAL-PASS or FAIL, lead forwards the memo to
synthesizer for revision. Synthesizer:
  - Walks each numbered challenge, applies the fix
  - Appends the round summary to the "### Revision log"
  - Posts a "revision complete" acknowledgement with the list of
    sections changed
  - Returns control to lead for the next round

Loop until PASS, or until 3 review rounds complete and remaining items
are explicitly acknowledged as non-blocking by the lead. Escalate to
the main agent if convergence stalls (same challenge surviving two
rounds; synthesizer claiming it cannot address a blocker; red-team
shifting goalposts across rounds).

Failure modes to handle:
  - Synthesizer context exhausts mid-loop (emits empty idle_notification
    or SendMessage becomes unavailable). Lead reports to main agent;
    main agent takes over the revision manually via Read+Edit and logs
    the salvage in the Revision log before continuing.
  - Red-team finds a high-severity bug the researchers missed (e.g. a
    factual error in the plan's premise). This IS the point of the
    loop — welcome it; do not short-circuit to PASS.

Final deliverable: synthesizer's PASS-verdict plan + red-team's
approving memo, both returned to me via the lead.
```

### Brainstorm Formation — Structured Debate

```
Create an agent team to compare approaches for: <PROBLEM>

Team lead orchestrates a 3-round debate. No code is written.

Round 1 — proposer (agent type: plan):
  Propose 2-3 concrete approaches. For each: trade-offs, rough effort,
  risk. Cite existing code / docs where relevant.

Round 2 — red-team (agent type: red-team, mode: debate_opponent):
  Attack each proposal's weakest assumption. Demand evidence.

Round 3 — proposer:
  Defend or concede. If conceding, refine or drop the proposal.

After debate, spawn synthesizer (agent type: plan):
  Produce final ADR: chosen approach, alternatives considered, why
  rejected, open questions.

Final deliverable: ADR returned to me via the lead.
```

### Debug Formation — Sequential + Post-Fix Review

Debug writes code. Work on a short-lived branch in the current workdir
(no extra worktree for the debug branch; stay in the task's worktree) so the user can review or discard easily.

```
Create an agent team to fix: <PROBLEM>

Before spawning teammates, team lead:
  - Remembers the current branch as <parent-branch>.
  - Creates a scratch branch: `task-force/tf-debug-<timestamp>` off
    <parent-branch>.
  - Reports the branch name back to me before any fixer changes land.

Sequential teammates (lead waits for each before spawning the next):
  1. debugger (agent type: debug) — diagnose AND fix in one opus pass on the
     scratch branch. Reproduce first, then identify the exact file:line of the
     bug and explain WHY it triggers, confirm the direction with an experiment,
     write the minimal targeted fix, and prove it with the case's `passes_needed` runs (CLAUDE.md §5 "Prove the Fix": 1 by default) under the exact config.
     Commit with a clear message. Do NOT merge back. Root-cause reasoning is the
     hardest step, so this runs on the strong model — NOT on research. (SYCL
     kernel root cause → `debug` diagnoses read-only and hands the fix to a
     `kernel-design-impl` teammate.) Name this teammate `debugger` exactly:
     capture-first applies to it. When the problem is a hang / timeout case
     (a harness `TIMEOUT` / cap line, a `timeout-no-stuck-evidence` INCONCLUSIVE,
     a deadline or join miss in a run log), `debugger` takes or reads a live
     capture before it theorizes, exactly like a stand-alone `debug`
     (`.claude/hooks/debug-capture-gate.py` acts on the `debugger` teammate at
     idle), and every experiment it asks the execution agent for (rule: docs/harness/executor-vs-runner.md) uses a
     `validation_status.py exec` command, so a raw diagnosis run still leaves a
     capture; the lead passes this paragraph in the teammate prompt.
  2. reviewer (agent type: red-team, mode: post_fix_reviewer) — question
     the fix: is it treating symptoms? Regression risk? Simpler
     alternative? Cite file:line evidence.

Final deliverable to ME (the main agent — not to the human user):
  - <parent-branch> name (so I can merge back if I accept)
  - Scratch branch name with the fix
  - Diagnostician report
  - Full diff of the fix
  - Reviewer verdict: MERGE / REFINE / REJECT with reasoning
  - Lead does NOT merge and does NOT show the user the verdict.

I (the main agent) then decide whether to adopt the fix. I compare the
team's output against my own task context before acting:
  - ADOPT → `git checkout <parent-branch> && git merge --no-ff
    task-force/tf-debug-<ts>` (locally; no push unless user asked; run it in the
    task's worktree, the one `task.py current` names, never in a sibling session's checkout).
    Then `git branch -d task-force/tf-debug-<ts>` to clean up.
  - REFINE → either re-run /laiath:task-force debug with a sharper
    problem statement, or take over the fix myself on the scratch
    branch, then decide ADOPT / REJECT.
  - REJECT → `git branch -D task-force/tf-debug-<ts>` to discard the
    whole experiment. Parent branch is untouched.

I surface my decision + one-sentence rationale to the user only AFTER
I've acted on the scratch branch. The user doesn't need to review
every intermediate verdict — they see the final outcome on the parent
branch.
```

---

## Step 4: Receive Results & Act `[AI]`

The team lead returns a synthesized report inline — no polling, no report
file paths, no session dir. Read the lead's message, then:

- **Research**: the returned plan has already passed at least one round
  of post-synth red-team review (see Phase 3 of the Research Formation).
  Confirm the red-team PASS/CONDITIONAL-PASS verdict is attached, then
  fold findings into your current work or recommend next step. If the
  verdict is CONDITIONAL-PASS, surface the preconditions to the user
  before proceeding to implementation.
- **Brainstorm**: surface the ADR to the user for decision.
- **Debug**: you (the main agent) judge whether to adopt the fix —
  merge the scratch branch back into the parent branch yourself, refine
  it, or discard it. Report only the outcome to the user, not every
  intermediate verdict. See the debug formation for the exact protocol.

If the team lead reports `FAIL` / `REJECT` / unresolved disagreement, re-run
with a refined problem statement rather than forcing a conclusion.

---

## Formations Quick Reference

| Formation  | Orchestration | Teammates (agent types)                                       | Writes code? |
|-----------|---------------|----------------------------------------------------------------|--------------|
| research   | parallel + synth + post-synth red-team loop | research × 2 + red-team → plan → red-team (≥1 revision round) | No           |
| brainstorm | debate         | plan + red-team × (N rounds) → plan                            | No           |
| debug      | sequential     | debug (diagnose+fix) → red-team                                 | Yes (branch) |

Teammate types live in `.claude/agents/`. Add new formations by defining a
new prompt block in this file.

---

## Key Principles

- **Always at least one red-team teammate** per task force.
- **Red-team mode varies by formation**: parallel_adversary (Research
  Phase 1), post_synth_reviewer (Research Phase 3), debate_opponent
  (Brainstorm), post_fix_reviewer (Debug). State the mode explicitly in
  the team prompt.
- **Research formation requires the post-synth review loop** (Phase 3).
  Landing a plan on the main agent WITHOUT a red-team verdict attached
  is a protocol violation — a plan that "just converged at synthesizer"
  has historically hidden factual errors (wrong endpoints, silent stubs,
  missing edge cases) that red-team catches in one extra pass.
- **Synthesizer must stay live after its first draft** in the Research
  formation. Do not shut it down until the loop ends at PASS or is
  explicitly abandoned by the lead.
- **Every revision must append to a "### Revision log" section** in the
  plan so reviewers can trace which concerns were raised in which round
  and how each was addressed.
- **Synthesizer context-exhaustion salvage**: if synthesizer's context
  budget runs out mid-loop (detectable via empty idle_notification or
  SendMessage returning "not available"), lead surfaces this to the main
  agent immediately. Main agent either restarts the loop with a fresh
  synthesizer or takes over revisions manually via Read+Edit, logging
  the salvage in the Revision log. Do not silently abandon the loop.
- **No extra git worktree for debug branches.** Debug writes to a branch in the current workdir, which is the task's worktree (`meta.worktree`).
- **Research / Brainstorm**: no code changes, only a report / ADR.
- **Debug**: code stays on a branch until the user approves merging back.
- **No automatic timeout**: convergence is driven by the team lead, not a
  timer. Recommended convergence cap: 3 review rounds for Research.
