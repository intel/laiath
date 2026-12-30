# Pitfall reachability audit

Why a known pitfall or rule failed to load at the moment an agent needed it, one row per statement site, one fix per cause class. The registry that carries the fixes is `docs/harness/pitfalls.yaml` (explained in `docs/harness/pitfall-registry.md`); the launcher and probe library is `tools/server/laiath_server.sh`; the rule for server launch and probe is owned by `.claude/commands/laiath/start-laiath-api.md`.

Evidence date: 2026-12-28. The incidents: a hand-written launch script hit exit 127 (`liblaiath_kernels.so` not found), and a hand-written probe got HTTP 404 `model_not_found` for model `default` on every request. A similar model-id 404 happened ten days earlier in a long-turn benchmark task.

## Cause classes and the fix that lands

| Class | Cause | Fix that lands |
|---|---|---|
| C1 | No pre-action hook event: the call is made before any text reaches the agent | Action advisor: a PreToolUse hook matches the command or written file against a registry row trigger and injects the one-line prevention once per session per row |
| C2 | Subagent gets nothing: always-loaded text and session-start text do not reach every subagent type | Dispatch rows: `inject-subagent-context.py` adds the registry rows tagged for the dispatched agent type and stage |
| C3 | Injection budget: a new item would exceed the cap | Cap-bound block: the dispatch block is bounded in size and the budget file is never loosened |
| C4 | Card link only: the rule is a pointer the agent may never read | Card pointer plus registry: the five cards carry the launcher pointer, and the registry row (not the card) is what the hooks inject |
| C5 | Agent hand-writes a launcher or probe and bypasses the helper | Launcher library plus action check: `laiath_server.sh start, probe, smoke, stop` bakes in the library path and served model id, and the PreToolUse trigger fires on the hand-written command |
| C6 | Signature-only knowledge: the failure text is known but nothing keys on it | Registry triggers: each row carries a trigger, a signature and a fix, pinned by a sample-text test |

## Delivery experiment

The delivery experiment asked whether the advisory text reaches a subagent. Result as recorded: INCONCLUSIVE (confounded), not a negative.

- A runner subagent ran an echo with an unset `$BIN` and `laiath-api` in the text, a python print of `model default`, and a failing `ls`. It saw no pitfall line and no hook text on any of them.
- The session's hooks came from the primary checkout, whose settings had no pitfall-advisor entry; only the feature worktree had them. So the advisor was not registered in that session and silence is expected.
- The same runner did receive hook text at spawn (the SubagentStart rule card). So the dispatch-time channel reaches subagents; the action and failure channels are untested for subagents.
- The three commands were weak triggers (an echo mention, no launch).

Rating used in the table: dispatch channel delivered (observed); action channel (PreToolUse) and failure channel (PostToolUse on a failed Bash) unverified for subagents. Repo code shows PreToolUse payloads for a subagent call carry the agent type and id, which supports the action channel, but that is not a delivery observation. To close it, re-run with a real launch-shaped command and a failing request carrying model `default`, once as main and once in a subagent, in a session whose project directory registers the advisor.

## Audit table

| Site | Reached before the action | Cause class | Fix that lands | Delivery experiment result |
|---|---|---|---|---|
| 1. Missing `liblaiath_kernels.so` without a library path (try-the-engine doc, plan card RA template, `ra-launch-unwrapped` lint, `server_env`, launcher library) | No: testset drivers and RA rows only; no card of an agent writing its own launch script | C4, C5, C6 | Rpath link plus launcher library plus registry row `P-LAUNCH-LIBPATH` (action trigger on a bare `laiath-api` launch) | Dispatch: delivered (observed). Action and failure: unverified for subagents |
| 2. Probe must use the served model id, not `default` (lint `model-id-unserved`, `served_model` helpers, start-laiath-api) | No: lint runs on testset files only | C4, C5, C6 | Registry row `P-MODEL-ID-UNSERVED` (trigger on a chat-completions probe with model `default`) plus `laiath_server.sh probe` reading `/v1/models`; the owner doc now states 404 `model_not_found` | Dispatch: delivered (observed). Action and failure: unverified for subagents |
| 3. Smoke first: one foreground start, request and kill before a multi-minute sweep | No: no rule text for agent-written launch scripts | C1, C6 | Registry row `P-SMOKE-FIRST` plus `laiath_server.sh smoke` | Dispatch: delivered (observed). Action and failure: unverified for subagents |
| 4. Failed-call catalog of the runner error playbook | Only runner and executor cards point at it | C4, C6 | Playbook rows E7, E8 and E14 name registry rows `P-ENV-MISSING-TOOL`, `P-DISK-QUOTA` and `P-DEVICE-NOT-READY`; those three rows have no `dispatch` block (action trigger and signature only), so only the launch and probe rows get dispatch injection | Action and failure: unverified for subagents; no dispatch channel for these rows |
| 5. One server at a time | No: card text only | C1, C4 | Launcher library refuses a second server; card pointer | Action: unverified for subagents |
| 6. Run through repo launch scripts and stop servers you started | Card link only; debug reaches it by a reference file | C4, C5 | Card pointer in debug, runner, executor, plan, check plus action trigger on hand-written launches | Dispatch: delivered (observed). Action: unverified for subagents |
| 7. Background waiting (no sleep-poll, nohup, trailing `&`) | Yes: PreToolUse hook denies at the action | none (reference case) | none needed; this is the model the action advisor follows | Not part of the experiment |
| 8. Hand-back with live background work | Yes: hook at the hand-back | none (enforced) | none needed | Not part of the experiment |
| 9. Scratch and temp location | Yes: PreToolUse hook denies at the action | none (enforced) | none needed | Not part of the experiment |
| 10. Disk check before a download, mmap test of a GGUF | Partly: always-loaded text; leaf subagent types that omit the project instruction file do not get it | C1, C2 | Registry row `P-DISK-QUOTA`: PreToolUse trigger on `rm -r`, signature on quota errors; it has no `dispatch` block, and the df and mmap rule itself stays text in the owner doc | Action: unverified for subagents; no dispatch channel |
| 11. Remote box scripts (ssh batch mode, environment sourcing) | Text only; the agent writes its own remote script | C4, C5 | Registry row `P-ENV-MISSING-TOOL` covers only install commands (`pip`, `apt`, `rustup`, `winget`); ssh batch mode and environment sourcing have no row, only the launcher library for the server part | Action: unverified for subagents; no dispatch channel |
| 12. Plan RA environment template | Plan card only; debug and executor do not get it | C2, C4 | Launcher pointer in the other cards; registry dispatch rows | Dispatch: delivered (observed) |
| 13. Model-id rule for benchmark scripts (second incident) | No: no rule beyond site 2 | C5, C6 | Same as site 2: registry row plus probe in the launcher library | Dispatch: delivered (observed). Action: unverified for subagents |

Control group (enforced at the action today): sites 7, 8 and 9. C3 was measured as no cause for these sites; the dispatch block stays inside the existing subagent injection cap and the budget file is not loosened.

## Maintenance

A change to a pitfall rule goes to its owner doc first (the row's `owner_doc`); the registry row, the cards and this table follow it. `.claude/hooks/tests/meta/test_pitfall_alignment.py` pins the agreement: each row's owner doc names its id, the owner doc has no claim that `default` gives HTTP 403, each of the five cards carries the launcher pointer, this table lists all six classes, and the runner error playbook has no reference to a server section that does not exist.
