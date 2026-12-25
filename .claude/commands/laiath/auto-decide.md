---
description: "Guardrail decision maker that resolves option choices against the stated target without asking menus."
---

# Auto-Decide -- No-Tradeoff Decision Maker

> Invoked by the main agent (or any subagent) whenever it is about to
> surface a "which option do you prefer?" / "should I do A or B?" /
> open trade-off menu to the human user.
>
> Default position: **the user already told you the target. Decide
> against the target. Don't ask.**

This skill is a guardrail against menu-asking behavior -- the failure
mode where the agent slips into "let me present options" when the
original goal already implies the answer, and ends up sharing blame
for the choice instead of doing the work.

---

## Triggers -- invoke this skill BEFORE asking the user

Run this skill whenever any of the following is true:

- You are about to write text shaped like "do you want A, B, or C?" /
  "which approach do you prefer?" / "should I prioritize X over Y?"
- You are about to call `AskUserQuestion` with options that are all
  technically valid but differ in trade-offs (effort / risk / scope).
- You are holding multiple paths open in a plan / TODO without naming
  a winner.
- You catch yourself writing "this is a judgment call" or "depends on
  your priorities" -- those phrases mean you have stopped doing the
  judgment the user pays you to do.

### Legitimate exceptions -- the only questions that go to the user

The "Questions to the user" bullet of `CLAUDE.md` owns this list; this is its
copy, so the skill can be run alone. Do NOT auto-decide on these; ask the user,
with the record flags of that bullet:

- **Credential** (`--user-only-reason credential`): a password, key or login the
  agent cannot get; record it with decide.py record --escalate first, with a
  failed `--probe`.
- **Secret** (`--user-only-reason secret`): a value only the user holds;
  record it with decide.py record --escalate first, with a failed `--probe`.
- **Resource access** (`--user-only-reason resource-access`): a path, repository
  or service the agent cannot reach (a file location on the operator's box);
  record it with decide.py record --escalate first, with a failed `--probe`.
  A file that can be downloaded (model weights, an HF checkpoint, a dataset)
  is not resource access while a download route works: download it (headless
  needs no approval). Headless, an input nobody can supply ends the run on an
  `INFRA-ABORT input-missing` line (`CLAUDE.md`, Questions to the user, step 16).
- **Authorization** (`--user-only-reason authorization`): approval of an action
  only the user can authorise (merge into a protected branch, release, landing, an irreversible destructive
  operation such as a force-push or the deletion of a branch with unmerged work,
  acting outside the task scope); record it with decide.py record --escalate
  first. Passing, waiving or relaxing a pass criterion is not a user question
  in any run mode: decide it here (a FAIL-FINAL goes to debug, then check
  `CHECK-MODE: gate`). Headless (`LAIATH_HEADLESS_GOAL=1`) no one can answer: an
  authorization is approved by the run and recorded (the action is carried out,
  one approvals row is written), and only a credential or a secret ends the run
  with `INFRA-ABORT user-only <kind> <d-id>` (`docs/harness/option-pipeline-v2.md`,
  section 5.8).
- **A section 4 condition 3-7** (`--section4-condition <3-7>`): 3 binding
  conflict (a Block or High architectural conflict raised by red-team is one),
  4 irreversible tie, 5 unresolvable evidence, 6 loop guard, 7 departure from a
  stated user understanding (product intent the request does not pin down and
  that changes what the user asked for); record it with decide.py record
  --escalate first.

Question form (the one owner is step 8 of the "Questions to the user" bullet of
`CLAUDE.md`): the question names its record's `d-` id and the subject (an
approval reads "May I <action>?"), the record has exactly one `--alt`, and no
option is labelled "(Recommended)". A denied question gets a new record and a
new `d-` id; a second denial of the same record means stop and report the
blocked work.

If the question matches one of these, record it, ask it with its one `d-` id
and exit this skill. Everything else, including a product or scope question
the request settles, you decide here and record. Otherwise continue.

---

## Step 1 -- Restate the target in one sentence `[AI]`

Look at the active task / PRD / most recent explicit user message.
Write the target back in one line:

> Target: `<verb> <object> such that <success criterion>`.

Example:
> Target: implement per-TC pass criteria so the pipeline's PASS/FAIL
> signal reflects what each WL MD actually claims.

If you cannot finish this sentence from the available context, that
is a real ambiguity -- ask the user. Otherwise continue.

---

## Step 2 -- Strike the trade-off framing `[AI]`

Whatever menu you were about to present, write the options down and
delete the framing phrases:

- "X is faster but Y is more complete"
- "X has lower risk but Y is more thorough"
- "X is cheaper but Y better matches spec"

Trade-off framing is the tell that you are about to share blame for
the choice. The user already named the target -- options that move
AWAY from the target are not real options, they are noise.

For each remaining option, answer TWO questions:

> (1) Does this option strictly serve the target's success criterion?
> (2) Does it fix the ROOT CAUSE -- or only make the symptom disappear?

An option FAILS (2) -- it is a **workaround**, not a fix -- when it turns
the metric green by any of: reinterpreting data outside its contract,
suppressing / ignoring the error, treating a downstream artifact as
upstream truth, or special-casing the failing input. A workaround does
NOT serve the target even when the symptom clears -- it will resurface.
Keep only the options that answer YES to BOTH.

Guard against a **symptom-framed target**: if your Step-1 target reads
like "make the dropped value get extracted" / "make the metric pass",
that framing lets any patch "serve" it. Re-state the target as the
underlying correct behavior / invariant, then re-test the options.

- If exactly one survives: that's the answer. Go to Step 4.
- If none survive -- OR every survivor is a workaround: STOP. This is
  NOT a decision to auto-make. The root cause isn't understood yet (or
  every option is a patch). Go root-cause it -- that is a research task,
  not an auto-decide. Do NOT pick the least-bad patch, and do NOT invent
  a fifth option to ask about.
- If multiple survive: go to Step 3.

---

## Step 3 -- Pick the most correct, not the cheapest `[AI]`

Among the surviving options, pick the one that maximizes correctness
against the target. Explicitly **ignore**:

- Implementation effort / lines of code.
- Generic *delivery* "risk" framing (effort, blast radius, "might break
  something") -- that is handled by tests + review, not by picking a
  smaller change. **This is NOT a licence to ignore correctness risk.**
  "This option would do the wrong thing in cases X" / "it violates
  invariant Y" / "it acts on data the producer never committed" is a
  *correctness* objection -- it disqualifies the option back at Step 2
  (it does not serve the target); it is not a risk to defer to tests.
- Backwards-compat with prior failed attempts that the user has
  already moved past.
- Aesthetic preferences ("cleaner", "more idiomatic") if they conflict
  with strict spec adherence.
- **Skill / module scope boundaries.** "This belongs to a different
  layer / skill / crate" is not a tiebreaker. If the user's target
  cannot be met without touching another layer, touch it. The agent
  is paid to deliver the target end-to-end, not to defend
  organizational boundaries between Python pipeline code and Rust
  engine code (or any other split). Cross-layer changes in service
  of the target are the correct work, not scope creep.
- **Session-time framing.** "This is a multi-day refactor" is a
  description of the work, not a reason to defer. If it's required
  for the target, plan it (use TaskCreate to break it into stages),
  start it, and continue across sessions if needed. Deferring is
  only correct when the user explicitly bounds session scope OR
  when one of the legitimate exceptions above applies (the four
  kinds and section 4 conditions 3-7).

The tie-breaker question is:

> If someone audits this codebase against the spec a year from now,
> which option survives that audit best?

Pick that one.

### Failure mode — deferring engine work because "pipeline scope"

A recurring trap: the user's target is "all WLs in the release-notes
pipeline pass their gates", but pipeline-side fixes alone leave 4
hard gaps unaddressed (engine TODOs, missing telemetry, kernel
behavior). The wrong move is to scope the session to "pipeline only"
and call the engine gaps "out of scope". The right move is to plan
the engine changes as additional stages within the same target,
warn the user about session-time / build-cost implications, and
proceed.

The user's explicit feedback that triggered this rule:

> "The target is to make all tests running as expected. Without
> filling these gaps, the target cannot be met. If /laiath:auto-decide
> misleading you, could you update it? We need focus on the target,
> and fill all gaps."

Translation: target supremacy beats scope tidiness. Update the rule.

### Failure mode — auto-deciding a workaround because it "serves" a symptom-framed target

A recurring trap: the options handed to auto-decide are ALL workarounds
(they clear the symptom without fixing the root cause), and the target
was phrased as the symptom ("get the dropped tool-call extracted"), so a
workaround trivially "serves" it and sails through Step 2. auto-decide
then dutifully picks the "most correct" workaround -- and a correctness
objection ("this scans a channel the model never committed as an action,
so it may execute deliberated-then-rejected calls") gets waved off as
"generic risk, handled by tests." Result: a shipped patch that violates
model intent, root cause untouched.

The user's explicit feedback that triggered this rule:

> "'When the main parse yields 0 tool_calls, scan the reasoning again with
> an XML parser' is a workaround, not a real fix, and it may go against the
> model's intent and cause other problems. Why did auto-decide pick a
> workaround solution like this?"

Translation: auto-decide must NOT choose among workarounds. If every
option is a symptom-patch, that is a signal the root cause is not yet
understood -- STOP and go root-cause it (Step 2). And a correctness /
semantic-intent objection disqualifies an option (Step 3); it is not
deferrable "risk."

---

## Step 4 -- Record + proceed `[AI]`

Record the decision inline in your next reply to the user (NOT in a
separate file -- the audit trail is the conversation transcript) in
this exact shape:

> **Decision**: `<chosen option>`.
> **Target**: `<one-line target from Step 1>`.
> **Rejected**: `<other option>` (`<why it fails the target>`); ...

Then immediately begin implementation. Do NOT pause for the user to
confirm. Do NOT say "let me know if this works for you" -- that is
the menu-asking pattern wearing a hat.

If the decision later turns out wrong because of information that
was not available at decision time, fix forward. A wrong decision the
user can correct beats a stalled inbox.

### Step 4b -- Alternatives and tier (option pipeline) `[AI]`

Every decision you record here also carries the option set and a tier, so it can
be audited and corrected later (design `docs/harness/option-pipeline-v2.md`):

- List at least 2 alternatives (the survivors of Steps 2 and 3 and the most
  reversible rejected one), one line each, with reversibility R0, R1 or R2.
- Tier the alternative you chose: T0 (git-revertable, one workstream: one
  top-level directory, at most 5 files), T1 (anything else), T2 (irreversible,
  externally visible or cross-scope).
  A decision that sets what the task builds or its scope is T1 at least, even
  when its record touches one file.
- T0: emit the `decision-json` block described in the conduct text and go.
  T1 or T2: run `/laiath:option-pipeline` first and cite its record as
  `pipeline_ref` in the block. A subagent cannot run it (it cannot dispatch
  scouts): it returns the option set (the alternatives with reversibility, the
  tier, its recommendation and what would overturn it) to its parent and takes
  the most reversible option meanwhile; the parent runs the pipeline and cites
  the record.
- In an interactive session this adds nothing to the Step-0 exceptions: a
  question that needs the human is still asked normally and its answer relayed
  verbatim.

---

## Anti-patterns -- don't do these

| Pattern | Why it's wrong | Replace with |
|---|---|---|
| "I could do A or B, what do you prefer?" | You have context the user doesn't; decide. | Decide. Record. Proceed. |
| "There's a trade-off between X and Y..." | If both serve the target, there's no trade-off worth surfacing. | Strike the framing; pick the one that serves the target. |
| "I'll let you decide whether to..." | You are paid for the judgment. | Make the judgment. |
| "Want me to also..." | Either it's in the target (just do it) or it isn't (don't). | Match scope to the target without asking. |
| Three-column comparison table with "Recommended" on one row | The Recommended column is the answer; the other rows are blame-sharing. | Take the recommended path; drop the table. |
| "This is a judgment call" | That's a description of your job, not a question. | Make the call. |
| "Metric's green, so it's done" -- achieved by reinterpreting data / suppressing the error / special-casing the input | That's a workaround: symptom cleared, root cause untouched; it resurfaces. | Root-cause it. If ONLY workarounds are on the table, that's a research gap, not a decision -- STOP and investigate. |
| "That side effect is just risk, tests will catch it" (when the side effect is the option doing the wrong thing) | Correctness objections disqualify the option; they are not deferrable delivery-risk. | Send it back to Step 2 -- it does not serve the target. |

---

## Worked example

**Context**: User said "I select C, focus on correctness, no
trade-offs" for the WL pass-criteria pipeline work.

**Sub-decision that comes up mid-implementation**: When parsing
`**Pass criteria**` bullets, some criteria reference per-quant
thresholds (Q4_K_M vs Q5_K_M). The current run loads one GGUF
(Q4_K_M). Three options:

- (a) Skip Q5_K_M criteria entirely (don't parse).
- (b) Parse and evaluate them against the Q4 run anyway.
- (c) Parse them, mark scenario `SKIPPED` with reason
  `quant_not_loaded`, keep the audit trail.

**Run auto-decide**:

> **Target**: pipeline's `status` reflects what each WL MD claims,
> auditable a year out.

Apply Step 2:

- (a) Hides the criterion -- a future audit sees "no Q5 check ever
  existed" -- fails target.
- (b) Evaluates a Q5 threshold against Q4 numbers -- false negative
  -- fails target.
- (c) Preserves the audit trail; correctly reports "didn't run this
  quant"; supports future multi-quant runs without re-parsing -- serves
  target.

**Decision**: (c). Proceed.

No `AskUserQuestion`. No "what would you like?". Decision recorded
in the reply that follows, then code.

---

## Coordination with other skills

- **red-team's architecture check** (Block / High rows) -- goes to the
  user as section 4 condition 3, recorded with decide.py record --escalate
  first; this skill does NOT auto-decide architectural invariant breaks.
- **task-force** -- the post-synth red-team verdict (PASS /
  CONDITIONAL-PASS / FAIL) is decided by the red-team, not this skill.
  Auto-decide does not over-ride that gate.
- **brainstorm** -- during the explicit brainstorm phase the user has
  invited multiple-choice questions; auto-decide is OFF during
  brainstorm. It re-activates once the brainstorm output is locked.

---

## Acceptance test

The skill is working if, over a 10-turn implementation session, the
number of `AskUserQuestion` invocations and "which would you prefer?"
sentences in the agent's output is `<= 1`, AND that one invocation
falls under one of the legitimate exceptions (the four kinds or a
section 4 condition 3-7, with its escalation record).
