---
type: reference
---
# Claim delivery canary runbook

Three claim-audit deliveries (cases 1 to 3) are switched off until a live run proves that the harness
delivers them. Each has a proof list in `.claude/hooks/claim_schema.json` and an
environment variable that adds a combination for one canary run only. The variable is
exported in the shell that starts `claude`, never in `.claude/settings.json` (the test
`test_settings_no_canary_env` of `test_ca5_settings_seal.py` refuses any `CLAIM_` key there).
A list gains a combination only in a commit that cites the transcript lines of a passed case.

| Case | What it proves | Variable for the run | List it fills on a pass |
| :-- | :-- | :-- | :-- |
| 1 | The registration call of main reaches the dispatcher with the prompt the hook rewrote (`updatedInput`), so one call registers and dispatches (PASSED on Claude Code `2.1.112`, promoted to `registration_update_proved`) | `CLAIM_GATE_PROVE_REG_UPDATE=main:Agent` | `registration_update_proved` |
| 1b | The registration call of an author subagent reaches the dispatcher with the prompt the hook rewrote (`updatedInput`), stamping `claim_id` in `<task>/claims/<agent>-<slug>.yaml` in one call (PASSED on Claude Code `2.1.112`) | `CLAIM_GATE_PROVE_REG_UPDATE=subagent:Agent` | `registration_update_proved` |
| 2 | A deny of the dispatch gate reaches an author subagent that calls the dispatcher (PASSED on Claude Code `2.1.112` in a recorded subagent transcript, promoted to `deny_delivery_proved`) | `CLAIM_GATE_PROVE=subagent:Agent` | `deny_delivery_proved` |
| 3 | The `VERIFIED CLAIMS` supplement of main's dispatch reaches both `kernel-design-impl` and `kernel-implement` by `updatedInput` | `CLAIM_GATE_PROVE_UPDATE=main:Agent` | `updated_input_proved` |

Cases 1, 1b, and 2 are proved and promoted in `.claude/hooks/claim_schema.json` (`"subagent:Agent"` in `deny_delivery_proved`, and `"main:Agent"`, `"subagent:Agent"` in `registration_update_proved`): a single `Agent(subagent_type="claim-audit-dispatcher", prompt="CLAIMS-YAML: .laiath/tasks/<task>/claims/<agent>-<slug>.yaml")` call registers the batch, atomically stamps `claim_id: c<n>` into the YAML file (read back from the stamped file or `claim_funnel.py ids <task>`), emits `additionalContext` with the `label -> c<n>` lines, and rewrites `updatedInput.prompt` to the id-only `CLAIM-BLOCKS:` dispatch prompt without a step-1 force-deny (`Skill` calls retain the two-call fallback). Author subagent `Agent` registration is observed in telemetry via `claim.author_agent_observed` (all authors share the single path in [docs/harness/claim-authoring-unified.md](claim-authoring-unified.md); no separate fallback route exists). Offline unit and replay tests exercise unproved / step-1 fallback paths strictly through synthetic dict-only `_CLAIM_TEST_UNPROVE` / `_CLAIM_TEST_UNPROVE_REG_UPDATE` keys (never read from live `os.environ`).

The list `updated_input_proved` is the delivery of the `VERIFIED CLAIMS` supplement to
`kernel-design-impl` and `kernel-implement` (slice S7); case 3 is its canary for main's
dispatch of both types (`inject-subagent-context.py` also rewrites those prompts, so the case
reads each subagent's first user entry, not the hook output).

Case 4 is the canary of a deny that is not built yet: a `PreToolUse(SubagentHandback)` deny on
`claim-audit-dispatcher` while a reviewer seat is pending. Until it passes, the dispatcher is told
in its own text to hand back only when every seat has a verdict row, and main reads the ledger
table that `claim-handback-ledger.py` adds to the hand-back prompt (an undecided claim shows as
`INTERIM`).

## Before any case

1. Use a scratch task in a LAIATH checkout on the branch under test; no real task's ledger.
2. Start from a fresh session, so the session's claim ledger is empty.
3. Note the session id and the transcript directory
   (`~/.claude/projects/<project>/<session>.jsonl`, subagents under `<session>/subagents/`).

## Case 1: registration rewrite for `main:Agent`

1. In the shell that starts `claude`, run `export CLAIM_GATE_PROVE_REG_UPDATE=main:Agent`,
   then start `claude` from that shell. Check with `/hooks` that the claim hooks are loaded.
2. Ask main to make one registration call with one throwaway claim entry: the fields and
   enum values are in `docs/harness/claim-entry-example.md`; use `downstream_agent: none`.
3. Pass when all three hold:
   1. The main transcript's `tool_result` of that call is `Async agent launched successfully`
      with no `is_error`.
   2. The dispatcher child's first user message (`subagents/agent-<id>.jsonl` line 1) equals,
      byte for byte, the id-only prompt: the fenced id array, an empty line, and the line
      `CLAIM-BLOCKS: .laiath/.claim-ledger/blocks/<session>`; the child then Reads
      `<id>.txt` there.
   3. `python3 .laiath/scripts/claim_funnel.py status <claim id>` shows the `declared` row,
      then round 1 opened at the first reviewer launch, with 3 vote launches.
4. Fail, and what it means:
   - (i) shows `claim-audit: registered`: the variable did not reach the hook. Check the
     shell and `/hooks`, then run again.
   - (ii) differs: the rewrite did not arrive. The claim stays `REGISTERED` by design (no
     round opens at registration). Record the transcript lines and keep the list empty.
5. On a pass: add `"main:Agent"` to `registration_update_proved` in one commit that cites the
   transcript lines of (i) and (ii). Do not touch `updated_input_proved`.

## Case 2: deny delivery for `subagent:Agent`

1. Same session as case 1, or a new one, with `export CLAIM_GATE_PROVE=subagent:Agent` in the
   shell that starts `claude`.
2. Ask main to dispatch `plan` with the instruction to register one claim entry in which
   `claim_kind` is left out (an entry the gate refuses).
3. Pass when both hold:
   1. The `plan` child's transcript holds a `tool_result`
      `PreToolUse:Agent hook error: claim-audit: entry` for its dispatcher call.
   2. The claim ledger of the session holds a `reg_denied` row whose `owner` is that child.
4. Fail: the child's dispatcher call was launched (`Async agent launched successfully`) with
   no deny. The deny did not reach the subagent; record the transcript lines and keep the
   list as it is.
5. On a pass: add `"subagent:Agent"` to `deny_delivery_proved` in one commit that cites the
   transcript lines.

## Case 3: supplement by `updatedInput` for `main:Agent`

1. In the shell that starts `claude`, run `export CLAIM_GATE_PROVE_UPDATE=main:Agent`, then
   start an interactive session from that shell (without the variable the gate denies the
   dispatch once with `supplement_fallback` and the case cannot pass).
2. From main, dispatch `kernel-design-impl` and then `kernel-implement`, each with standing PASS
   ids for its type and no `claim_ids:` line (cite them in the brief's `## Claims`).
3. Pass when, for both dispatches, claim-pass-gate answers with `updatedInput` that adds the
   `VERIFIED CLAIMS` block, and the subagent's first user entry holds it.
4. On a pass: add `"main:Agent"` to `updated_input_proved` in
   `.claude/hooks/claim_schema.json`, in one commit that cites the transcript lines of both
   dispatches. A pass for one type only adds nothing.
5. Fail: keep the supplement deny (`supplement_fallback`); a re-worded retry with the same
   claims is allowed once the block was shown.

## Case 4: deny delivery for `subagent:SubagentHandback` (dispatcher)

1. In an interactive session, with a probe `PreToolUse` hook on `SubagentHandback` that denies
   the call of `claim-audit-dispatcher` while one of its seats has no verdict row (the deny is
   not built: build the probe for this run only), dispatch `claim-audit-dispatcher` with 2 claims.
2. While a reviewer seat is pending, the dispatcher calls `SubagentHandback`.
3. Pass when the deny reaches it: the dispatcher's transcript holds the deny `tool_result` for that
   call, and its next turn cites the reason.
4. Check on the same run that main's hand-back prompt got the `[claim-handback-ledger]` table and
   that the pending claim shows `INTERIM` there (the shipped part; its offline proof is
   `test_claim_handback_ledger.py`).
5. On a pass: add `"subagent:SubagentHandback"` to `deny_delivery_proved` and enable the deny, in
   one commit that cites the transcript lines.
6. Fail: the hand-back went through with no deny. Keep the dispatcher text rule and the ledger
   table; record the transcript lines.

## After any case

Close the shell that held the variable. Nothing of the run is committed except the one
list change of a passed case.
