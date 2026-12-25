---
description: "Route, scout, review, and record Tier T1 and T2 engineering decisions without unnecessary user prompts."
---

# Option Pipeline -- route, check and record a decision above T0

> Invoked by the main agent whenever a decision is tier T1 or T2 (see the
> conduct text injected at session start, design
> `docs/harness/option-pipeline-v2.md`): a question you would have asked the
> user, or a choice you are about to make, that is not T0.
>
> Default position: **the user gave intent and scope once. Resolve the option
> set yourself, check it, record it, go.**

**Slash command**: `/laiath:option-pipeline`

A subagent never runs this command, even one that holds the Agent tool: it
returns the option set and its recommendation to its parent, and the parent
runs it. When the parent cannot dispatch `option-scout` or `option-reviewer`
(not among its dispatchable types), it builds the option set itself, decides,
records with `decide.py record`, and states `review: unreviewed` in the record
reason and in its report (DC-STD-005); it does not ask the user instead.

A worker report that carries an "owner decision needed" section, a question or
a "please confirm" is a signal for you to classify, tier and decide it, not to
relay it to the user. Only a question of the four kinds (credential, secret,
resource-access, authorization) or a section 4 condition 3-7 goes to the user,
and only when the worker returned it as `ask-user <d-id>: <question>` with a valid
escalation d- id (the `decide.py record ... --escalate` record, flags in the
repository CLAUDE.md "Questions to the user" bullet); you ask with that id.
Put this rule in every worker dispatch prompt.

---

## Step 0 -- Tier it `[AI]`

Tier is computed on the alternative you would choose, not on the question:

| Tier | When | Cost |
| :-- | :-- | :-- |
| T0 | git-revertable (R0), one workstream (one top-level directory, at most 5 files) | none: write the decision-json block and go; do not run this command |
| T1 | anything that is not T0 or T2 (T1 has no upper file or directory limit, and the audit flag `over-tiered:N` counts every decision declared above the floor of its own work: choose the lowest tier the rules give) | one `option-scout` dispatch plus one independent `option-reviewer` dispatch (the scout first, then the independent review), about 3 minutes |
| T2 | irreversible or externally visible (R2), or blast B3 (other repos, CI, settings or permission files, the harness's own gates, production; `decide.py record` refuses T0 when the chosen alternative names a harness gate file (list `gate_files` in `_option_pipeline_conduct.json`), more than 5 files, more than one top-level directory, a glob, or an R2/B3 term: record such work as T2 with `--blast B3`) | one `option-scout`, three `option-reviewer`, synthesis; 7 to 10 minutes |

A decision that sets what the task builds or its scope is T1 at least, even when its record touches one file.

A hook may print `lineage: lq-...` and a tier hint when it stops or nudges a
question: keep the lineage id for the record (`lineage_id`).

Not for this command: a credential value you cannot obtain, and a question of
the four kinds or a section 4 condition (ask it with an escalation d- id, as the
repository's ask-user rules say; a credential, secret or resource-access record
needs `--probe <kind>:<target>` and a question whose options are one supply
option plus decline options, CLAUDE.md "Questions to the user").

## Step 1 -- Dispatch the scout, then the reviewer (T1) or the reviewers (T2) `[AI]`

Dispatch with `subagent_type: "option-scout"`. Prompt lines: first line `MODE: T1` or
`MODE: T2`, exactly one of them (the dispatch hook denies a scout prompt without it or with both), the question or choice, the user's scope text, the files in play, and
`lineage: <id>` when you have one.

One scout run serves one decision: its candidates (at most 8) answer one question. When one pass of work
raises several decisions, dispatch one scout with one line `DECISION: <id>: <question>` per decision; it returns
one group per decision (`option-scout.md`, Output). Run the reviewer or reviewers and the synthesis (Step 2) per
group, write the groups into one bundle file outside `records/`, and record them with
`python .laiath/scripts/decide.py record-bundle --from <bundle.json>`: it writes one pipeline record per group
(Step 3), checks every record before it writes any, and never replaces a different file. Bundle shape:
`{"v": 1, "session_id": "<session_id>", "tier": "T1", "scout": {"agent_id": "<scout agent id>"}, "groups": [{"record_id": "pr-...", "candidates": [...], "reviews": [...], "synthesis": {...}, "safe_fallback": "..."}]}`
(a group may add `lineage_id` and its own `tier`). Then record each decision with its own `--pipeline-ref` (Step 4).

- T1: the scout returns candidates only (it never reviews its own set). Then
  dispatch ONE `option-reviewer` (an agent other than the scout) with the line
  `DIRECTION: general` plus the candidate set, and copy its returned review
  (`direction` is `general`) into the record unchanged.
- T2: the scout returns candidates only. Then, in ONE message, dispatch three
  `option-reviewer` agents in parallel, each with exactly one direction line:
  `DIRECTION: feasibility`, `DIRECTION: reversibility-blast` or
  `DIRECTION: intent-scope`, plus the candidate set. Each returns one review
  JSON block.

Do not read the source yourself to second-guess them in a headless run; route.
Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md.

In a headless run (`LAIATH_HEADLESS_GOAL=1`) an escalated authorization record is not a user question: the run approves the action itself, takes the most reversible option, and writes the record for the trace and an approvals row; only a credential or a secret record ends the run.

## Step 2 -- Synthesis `[AI]`

Pick the best OPERABLE candidate now. Operable means this task's own work, within its scope, can do it with the code and tools that exist or that the task adds (the code the task has to write does not make a candidate inoperable). Write down:

- `chosen`: the candidate id.
- `why_operable_now`: why it can be done now.
- `overturn_evidence`: what would overturn it (at least one item).
- `cheapest_next_check`: the cheapest check that would catch a wrong choice.
- `safe_fallback`: what to do if the check fails.

Checklist for the record you write in Step 3:

```text
1. record.session_id = the session_id line of the conduct text.
2. record.tier = T1 (one reviewer) or T2 (three reviewers).
3. scout.agent_id = the agentId of the option-scout Agent result.
4. each review.agent_id = the agentId of its option-reviewer Agent result.
5. T1: one review with direction general; T2: feasibility, reversibility-blast, intent-scope.
6. synthesis.chosen = a candidate id = decide.py --chosen; then decide.py record ... --pipeline-ref <record_id>.
```

Outside the authorization envelope (the scope text; when silent: local commits
plus own-branch push and PR create, no force-push, merge, release, publish or deletion of unmerged work) take the most
reversible candidate and record the gap. Run the cheapest check now, then record its result as in the last paragraph of Step 4 (`--check-status run-pass` or `run-fail`).

## Step 3 -- Write the pipeline record `[AI]`

Write ONE JSON file with the `Write` tool to
`.laiath/.option-pipeline/records/<lineage>__<record-id>.json` (use
`nolineage__<record-id>.json` when no lineage id was printed). Shape: the schema
`.laiath/schemas/option-pipeline/pipeline-record.schema.json`. Rules the hooks
check: `session_id` is the value in the conduct text; T1 needs at least one
review with direction `general`, written by the independent `option-reviewer`
and never by the scout; T2 needs the three directions; `chosen` is a
candidate id; `record_id` matches `pr-[a-z0-9][a-z0-9-]{2,63}`; `scout.agent_id`
is the agent id of the option-scout run and every review carries the
`agent_id` of its option-reviewer run (the `agentId` the Agent tool result
shows; the stop-gate hook lists each run in
`.laiath/.option-pipeline/runs.jsonl`): a record whose ids have no run of that
agent type in this session is refused. Never write
`gate/`, `events.jsonl`, `ledger.jsonl` or `runs.jsonl` in that directory (hook-owned).

Not-able-to-decide record (section 4 escalation condition, `decide.py record --escalate
--section4-condition <3-7>`): after the scout and the reviewers ran, if the reviewers could not support
any candidate as decidable without the user, add a candidate with id `escalate` (the ask), then set
`synthesis.chosen` to `escalate`, `synthesis.not_able_to_decide` to `true` and `synthesis.question` to the
question text (it must share a word of 4 or more letters with the decision `--subject`); reviewers may
`oppose` the other candidates. Only main writes it (a subagent returns the option set to main). One record
backs one question, and the decision cites it with `--pipeline-ref <pr-id> --tier T1` (T2 as the tier
floor says); `--no-pipeline-reason` and T0 are refused. Never set the flag when a candidate is
decidable: that is a decision, not a question.

Minimal T1 record:

```json
{"v": 1, "record_id": "pr-rename-helper", "session_id": "<session_id>", "tier": "T1",
 "scout": {"agent_id": "a1f0c2d3e4b5a6978", "candidates": [{"id": "rename", "summary": "rename in place and update callers", "reversibility": "R0"},
  {"id": "keep", "summary": "keep the name and add a comment", "reversibility": "R0"}]},
 "reviews": [{"agent_id": "a2e1d0c9b8a79685f", "direction": "general", "risk": "low", "evidence_for": ["rename: only 3 callers"],
  "evidence_against": ["keep: leaves the misleading name"], "verdict": "support"}],
 "synthesis": {"chosen": "rename", "why_operable_now": "small change, callers are listed",
  "overturn_evidence": ["a caller outside the module fails to build"], "cheapest_next_check": "build the module and its callers"},
 "safe_fallback": "revert the rename commit"}
```

## Step 4 -- Emit the decision-json block `[AI]`

Record the decision with `python .laiath/scripts/decide.py record ... --pipeline-ref <record_id>`
(`tier.level` T1 or T2); that is the recording, and the stop-gate hook counts it.
The fenced `decision-json` block (the format is in the conduct text) is optional;
if you emit one, give it the same `pipeline_ref`. Then act on the choice; do not wait for confirmation.

If the check fails or new evidence arrives, run this command again one tier up.
A supersede is a new decision at a higher tier, so it needs a new scout dispatch
(and a new pipeline record); do not reuse the old record. Then re-record the old
decision with the same `--id`, `--superseded-by <new id>` and `--check-status run-fail`
(or re-emit its block with `superseded_by` and `check_status: run-fail`), and put
a `lesson` on the new decision.

When the check passes, re-record the decision with the same `--id` and `--check-status run-pass`;
the record defaults to `not-run`, and nothing else changes it.

## Budgets

T1 about 3 minutes wall, T2 7 to 10 minutes. These are targets, measured in the
controlled runs; stop early when the candidates are clear.
