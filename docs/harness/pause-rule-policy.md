---
type: reference
---
# Pause rule policy: when a run that records harness gaps stops

Status: written policy v0.2. No hook enforces it; it is a written policy for main and for the agent that
implements it. Thresholds come from one session and have not been calibrated against more runs (see section 8).
Location: this file is the owner. A telemetry task reads it from `docs/harness/pause-rule-policy.md`; nobody copies it
into a task folder, and a copy never overrides this file. `.laiath/workflow.md` points here.
Scope: gap-driven stops only (P1..P6). The no-pause rule for ordinary steps is owned by CLAUDE.md step 19. A user pause or question releases only the closing that answers that typed message; cause analysis of a compliance failure: `docs/harness/failure-attribution.md`.
Waiting is a state, not a step: a closing line that says you are waiting on, or will wait for, a result names a live agent id or background command id that exists now (check ListAgents or the process list first), whether or not tool calls ran in the turn; with nothing live the line is an announced step, the Stop hook blocks it (S8), and the next action that needs no wait is taken in the same turn.

When a wait-form line cannot be judged because its liveness is unknown (the transcript tail was truncated or the marker was lost, and no background task is listed), the Stop hook does not block it: `_option_pipeline.py` sets `s8_live_unknown` and `stop-gate.py` logs an `announced-step-live-unknown` allow event (S8) instead of an `S8` violation.
Applies to defects of any area of the harness (hooks, gates, scripts, agent definitions, workflow text, tool and shell
conventions, hardware facts), recorded with `docs/harness/gap-recording-guidance.md`. Every area is scored the same way
and uses the signals it has (section 3).
Not for defects in the model being enabled.
It replaces the earlier rule "pause at 10 gaps".

## 1. Terms

- **Finding**: one defect, with evidence, at one point in time. Findings are logged one row each.
- **Root cause (RC)**: the mechanism or document whose repair would remove the finding. Each finding is assigned an
  `RC-<letter>` when logged. Findings with the same RC are one unit for every count in this policy.
- **Actor**: an agent identity (`<session>:<agent id>` or `<session>:main`).
- **Stage**: one of the workflow stages (intake, scope, design, implement, review, validate, gate). A stage ends when
  its last dispatched agent has reported.
- **Evaluation cycle**: the interval between two consecutive stage ends, or between two self-audits of the gap file,
  whichever is shorter.
- **Gate event**: a hook-originated block or hold (a PreToolUse deny, a Stop hold).
- **Critical path**: the chain of steps that must complete before the next stage can begin.
- **New root cause**: a root cause that has no earlier finding. A repeat of a known root cause is not new.

## 2. Impact scoring

Each finding gets four integer scores 0-3. Score S = E + L + F + I (0-12).

| axis | meaning | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| E enforcement | the hard mechanism takes effect as designed | yes | cosmetic defect | partial, bypassable, or two gates disagree | absent or inverted for a class of callers |
| L loop/stall | an actor is trapped or forced to work around | no | 1 retry | workaround needed each time | actor stuck in a hold/deny loop it cannot exit |
| F frequency | how often it bites | never | 1 occurrence | 2-4 occurrences, or structural for a subset of callers | >= 5 occurrences, or structural for every run |
| I integrity | the audit/decision record gives false assurance | none | minor wording | record misleading | a verdict, report or record is wrong or unverifiable |

Levels (first match wins):

| level | rule |
|---|---|
| CRITICAL | S >= 9 |
| BLOCK | S in 7..8, or L = 3, or I = 3 |
| WARNING | everything else |

Scoring rules: score only what was observed or read from a log; mark any axis value inferred from design rather than
observed with `(inf)`; an `(inf)` value counts in S but the finding is reviewed again at the next stage boundary. The
scorer writes a one-line justification per axis.

## 3. Machine-checkable signals (auto-flags)

Each flag opens a finding for scoring within the same stage; it does not by itself set a level.

| id | signal | threshold | source |
|---|---|---|---|
| SIG-3 | repeat hold/deny | the same actor receives >= 3 consecutive gate events with no state change for that actor between them | the hook's own log, or the transcript marked `[reported]` |
| SIG-7 | gate-event volume | >= 6 gate events (any hook, any actor) within one stage | the hook's own log, or the transcript marked `[reported]` |

An area with a machine log defines further signals in its own signal document, with ids of the form SIG-n.

Measurement limits: a hook that leaves no log row that can be read (for example `plan-write-gate`) is counted for SIG-3
and SIG-7 only from agent reports or the transcript; mark such counts `[reported]`. An area with no machine signal
(workflow text, tool availability, hardware facts) is scored from the gap file rows alone.

## 4. Pause triggers

Triggers are checked in order after each finding is scored, after each agent returns and at the end of each evaluation
cycle.

| id | trigger | quantity | action class |
|---|---|---|---|
| P1 | critical finding | >= 1 CRITICAL | HARD STOP |
| P2 | loop | SIG-3 fires (>= 3 consecutive same-actor gate events, no state change) | ACTOR STOP, then escalate to HARD STOP if the actor's step is on the critical path |
| P3 | block mass | >= 2 BLOCK findings with >= 2 distinct root causes, or >= 1 BLOCK that sits on the critical path; a BLOCK with a logged work-around that the run continued past counts for neither quantity (counting rule 7) | STAGE STOP |
| P4 | gate-event volume | SIG-7 fires (>= 6 gate events in one stage) | STAGE STOP |
| P5 | warning mass | >= 10 WARNING findings with distinct root causes in one stage | REVIEW (no stop) |
| P6 | saturation | new root causes drop to zero across two consecutive evaluation cycles or stages, or every open gap cluster has a verified remediation path | SATURATION PAUSE |

Counting rules:

1. Count root causes, not rows. Merge findings with the same RC before applying any quantity above.
2. A finding found by a forensic audit the user asked for counts the same as one found passively; there is no discount.
3. Warnings never trigger P1-P4 by themselves.
4. A raw count of findings is not a trigger anywhere in this policy.
5. P6 counts new root causes of any area. A cycle in which a repeat of
   a known root cause was logged and no new root cause appeared counts as a zero cycle.
6. P6 needs two cycles of observation. One quiet cycle never fires it.
7. A BLOCK finding whose work-around is logged in the gap file, and past which the run continued, stays a scored
   BLOCK finding but does not count toward P3. A BLOCK with no logged work-around, or one the run could not continue
   past, counts as before.

User saturation request: when the user asks to pause because the findings have saturated (for example "pause when
nothing new turns up"), that request is P6 with the user's wording as the trigger text, and it applies to every area at
once. The user's request also sets the cycle length when it names one; otherwise the evaluation cycle above applies.
When the user asks for an immediate stop, that is a HARD STOP at the user's request and needs no scoring.

## 5. Actions

| class | main does | main does not |
|---|---|---|
| HARD STOP | dispatch nothing new; let agents already running finish but do not act on their results beyond logging; write a findings report with provenance; tell the user the trigger id, the quantities, and the evidence paths | start the next stage; record decisions on behalf of agents; work around the failed mechanism without the user's acknowledgement |
| ACTOR STOP | stop re-dispatching that actor for the held step; take the step to main or a different actor only if a documented reroute exists; log the reroute | retry the same actor more than the ceiling in section 6 |
| STAGE STOP | finish the current stage's in-flight agents, then stop before the next stage; report | begin the next stage |
| SATURATION PAUSE | finish the in-flight agents; run the self-audit of the guidance (section B7); write or update the pause README; tell the user the trigger text, the README path and the resume condition | open new probes to look for more gaps; start the next stage until the user says continue |
| REVIEW | schedule one batched review of the warnings at the stage boundary; no stop | |

A stop is scoped to "fix or reroute the failed mechanism", not "end the task": if a documented reroute exists (for
example main taking over a step that an author cannot do), the task may continue on the reroute after the user
acknowledges it for HARD STOP (section 7), or without acknowledgement for ACTOR STOP and STAGE STOP.

## 6. Ceilings

| item | value | note |
|---|---|---|
| author hold ceiling (same actor, same stop) | 3 | the harness value is set by the hook that holds the author; this policy proposes 3 |
| consecutive same-actor gate events before ACTOR STOP | 3 | SIG-3 |
| gate events per stage before STAGE STOP | 6 | SIG-7; provisional |
| distinct-root-cause warnings per stage before REVIEW | 10 | P5 |
| consecutive zero-new-root-cause cycles before SATURATION PAUSE | 2 | P6; provisional |

## 7. Resume conditions

| after | resume when |
|---|---|
| HARD STOP | the user says to resume, and the report states one of: the mechanism is repaired, or a reroute is named with its limits |
| ACTOR STOP | a reroute is logged, or the actor's step is moved |
| STAGE STOP | the stage's in-flight agents have reported and the open BLOCK findings each have an owner or a logged reroute |
| SATURATION PAUSE | the user says continue, or the fix session reports the remediation paths landed and the harness was reloaded |
| REVIEW | the batched review is written (no resume gate) |

## 8. Calibration status and replay

Calibration: one session (2026-11-05), 15 findings, one scorer. Axis weights are equal and untested; the L = 3 and
I = 3 overrides and every threshold in section 6 are proposals. P6 was added after later runs showed the policy had no
clean exit once new findings stopped; its two-cycle count is a proposal and has no replay yet.

The replay of an area's signals over a recorded session is recorded in that area's signal document.

To calibrate before enforcing: (1) replay the four axes and the section 3 signals over telemetry from earlier runs;
(2) check that CRITICAL and BLOCK fire on known-bad runs and stay silent on clean runs; (3) replay P6 on the gap files
of finished telemetry runs and check that it fires after the last new root cause, not before; (4) adjust the section 6
ceilings by observed false-stop rate; (5) record the result here under a new version number.

Known weaknesses: F is partly inferred for structural defects; SIG-3 and SIG-7 cannot see hooks that log nowhere; one
scorer means no inter-rater check; P6 depends on root causes being grouped honestly (self-audit item 2 of the
guidance).

## 9. Measurement commands (read-only; one command per call because `protected-path-gate` rejects chained reads of hook-owned state)

The measurement commands of an area belong to its signal document.

Dependency for SIG-3 and SIG-7: when this policy is implemented, their input for hook denials is the `hook.deny` lines
in `events.ndjson` that the gate hooks write through `_hook_errors.record_deny` (keys and paths:
`docs/harness/telemetry-files.md` section 1). A denial no repo hook emits (the platform `sleep` guard) has no such line
and is counted only from agent reports or the transcript.

## 10. Revision log

| version | date | change |
|---|---|---|
| 0.1 | 2026-11-05 | first draft: axes, signals, triggers P1-P5, ceilings, resume conditions, replay on one session |
| 0.2 | 2026-11-06 | committed to the repository as the owner file; scope widened to every area; trigger P6 (saturation) and the user saturation request added |
| 0.2 | 2026-11-07 | section 9: dependency of SIG-3 and SIG-7 on the `hook.deny` telemetry lines (no threshold or trigger changed, so no version bump) |
