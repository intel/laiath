---
type: reference
---
# Failure attribution: finding where an agent compliance failure came from

On-demand runbook. Read it when an agent broke a rule it was given (for example it closed a turn with open in-scope
work, skipped a required step, or ignored a hook message) and you must say why. It is not for a defect in a model
being enabled or a code bug: those go to `debug`. It is deliberately not loaded at session start.

Adapted from the Failure Attribution Protocol for Instruction-Driven Agents, reduced to the parts this harness can
act on. The cause codes F1-F8 are the rule-authoring failure codes; H1, E1, M1 and U extend them.

## 1. The rule of this runbook

1. A self-report ("I should have followed it", "my mistake") is testimony, not a finding. It is generated text and
   cannot see what was truncated, compacted away or never loaded. Use it for hypotheses only.
2. The output of an incident is a change to an input (a rule text, a message) or to a mechanism (a hook, a test),
   never an apology.
3. "Undetermined" is a valid result. "Model deviation" is concluded last, by elimination, and stays provisional.
4. Ask which inputs were present and which competed, not who is at fault.

## 2. Cause codes and the check that tests each

| Code | Cause | Check in this harness |
| --- | --- | --- |
| F1 | Not loaded | the rule text is absent from what the session injected (session-start snapshot, `AGENTS.md` / `CLAUDE.md` text) |
| F2 | Diluted | compliance differs when the rule sits in a smaller file; needs an ablation |
| F3 | Decays in session | compliance differs early versus late in one session; needs a replay |
| F4 | Conflicting sources | another loaded source, or a hook release, contradicts or outranks the rule: `git grep -n` the topic across rule files, then read the releases in `_valid_pause.py` |
| F5 | Ambiguous or bundled | two readers disagree on pass or fail for the same action |
| F6 | Bad checker, or impossible rule | replay the gate on the transcript; a wrong verdict means the checker is the defect |
| F7 | Redundant | behavior is unchanged when the rule is removed |
| F8 | Stale or wrong | the rule text disagrees with the hook constant or the repo today |
| H1 | Lost after load | the rule was present at start but not after compaction or truncation: read the compaction summary |
| E1 | Environment or tool defect | a tool error, denial or timeout near the violating step: `hook.deny` and `hook.error` lines in `events.ndjson` |
| M1 | Model deviation, provisional | rule present, current, uncontradicted and performable, yet violated; concluded only after F1-F8, H1 and E1 are ruled out |
| U | Undetermined | evidence is insufficient; say what is missing |

Several causes can act together: name a primary and list the others. Separate the originating error from errors it
propagated into later steps; the last visible error is often not the first.

## 3. Elimination order

Work down and stop only where evidence supports a cause.

1. Was the rule in context when the agent acted? No: F1 or H1.
2. Is the violation verdict correct? Re-run the checker. No: F6.
3. Is the rule current? Compare it with the hook constant. No: F8.
4. Does another source contradict or outrank it? Yes: F4.
5. Is the rule ambiguous, bundled or hedged? Yes: F5.
6. Could the agent perform it here? No: E1 or F6.
7. Long or dense session: note F2 and F3 as Plausible until an ablation tests them.
8. Would the rule have changed anything? No: F7.
9. All pass: M1, provisional, "no input defect found". That statement locates no fault; it asks for a mechanism.

## 4. Evidence tags and confidence

Tag every claim with one of:

- `OBSERVED`: quoted or located, with a `file:line`, log path or event name.
- `INFERRED`: reasoned from observed facts, not seen directly.
- `UNKNOWN`: a gap you name (a snapshot that was not kept, an event not matched by time).

Confidence words: Confirmed (an ablation flipped the outcome), Supported (mechanical evidence, or independent
reviewers agree), Plausible (one source of reasoning), Undetermined. Without an ablation the best a cause can reach is
Supported. Freeze the evidence (logs, transcript, hook state) before asking any agent about the incident, and do not
ask in the session that failed.

## 5. Recording a compliance incident

Use the compliance form of the gap command, which builds the Cause cell from a code and tagged evidence:

```
python .laiath/scripts/gap_record.py add --compliance --instruction "<rule, with source file>" \
  --observed "<violating action, quoted>" --evidence "<log or file:line>" \
  --code F4 --evidence-tags "OBSERVED: <locator>; INFERRED: <x>" ...
```

The command refuses a cause that is only a self-blame statement, a missing or unknown code, a non-U code without an
`OBSERVED` part, a U code without an `UNKNOWN` part, and M1 without `--eliminated` naming the codes ruled out. See
`gap_record.py add --help` for the exact flags.

Worked example, blameless. A closing line listed "remaining" items and made no tool call, while the work ledger held
ready items and no agent id was live. The rule text (start the in-scope next step in the same turn) was present in the
injected files, so F1 and H1 are ruled out; the hook constant matched the rule text, so F8 is ruled out. Reading the
release logic showed that a user message asking for an opinion released the closing for the rest of the session,
bound to that message rather than to the turn that answered it. Record: primary F4 (a release contradicting the rule),
`OBSERVED:` the release branch and two release events with that kind, `UNKNOWN:` whether the event matched the specific
closing by time. Confidence Supported for the mechanism, Plausible for this closing. M1 stays unconcluded because an
input and mechanism defect is already sufficient.

## 6. Remedy ladder and regression check

Take the first rung that fits: rewrite the rule; remove the conflicting source; narrow its scope or move it closer to
the action; add a verification step the agent can run; enforce it mechanically (a hook or test); delete the rule. For
M1 the remedy is a mechanism, because text has already proven insufficient. Every incident ends with the change, its
owner, and a test or replay that fails without it. Do not close with only a new sentence in an always-loaded file.

## 7. Telemetry to read

- `valid_pause.hit` in `events.ndjson`: which release fired (`kind`), `open_work` (open ledger items, untriaged
  entries and gaps at that moment) and `user_msg` (the key of the typed user message a user-pause release is bound
  to). A release with `open_work` above zero and a stale `user_msg` is the signature of the incident above.
- `hook.deny` and `hook.error` lines: environment causes (E1) and gate verdicts (F6).

The file map is `docs/harness/telemetry-files.md`; the pause rule and its release limits are
`docs/harness/pause-rule-policy.md`; the gap row format is `docs/harness/gap-recording-guidance.md`.
