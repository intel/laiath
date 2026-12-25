---
type: reference
---
# Claim authoring: the one canonical statement

Owner of the design. Every other text in the repository (CLAUDE.md, AGENTS.md, `.claude/rules/`, `.claude/commands/`,
`.claude/agents/*.md`, hook messages, docstrings and comments, `claim_schema.json` texts, generated `claim-schema` blocks,
`docs/harness/`, skills, test strings) states a subset of this file and never contradicts it. The mechanical lint is
`.claude/hooks/tests/core_gates/test_claim_canon_lint.py`; it reads the fenced `canon` block below and holds the denylist of
retired terms itself (so this file names none of them). A clause changes here first, then the lint, then the text.

```yaml
canon:
  author_agents: [red-team, check, kernel-design-impl, plan, debug, kernel-perf-optimization, profiling, scope, research]
  claim_roles:
    author:
      members: [red-team, check, kernel-design-impl, plan, debug, kernel-perf-optimization, profiling, scope, research]
      agent: required
      write: required
      launches: [claim-audit-dispatcher]
    executor:
      members: [implement, runner, executor, kernel-implement]
      agent: absent
      write: job
      launches: []
    lite-plan:
      members: [plan-lite]
      agent: absent
      write: job
      launches: []
    claim-dispatch:
      members: [claim-audit-dispatcher]
      agent: required
      write: absent
      launches: [claim-reviewer]
    claim-review:
      members: [claim-reviewer]
      agent: absent
      write: absent
      launches: []
    task-audit:
      members: [task-done-audit]
      agent: absent
      write: absent
      launches: []
    option:
      members: [option-scout, option-reviewer]
      agent: absent
      write: absent
      launches: []
  main_writes_claims: true
  claim_file: ".laiath/tasks/<task>/claims/<agent>-<slug>.yaml"
  main_prefix: main
  batch_cap_source: ".claude/hooks/claim_schema.json batch_cap"
  optional_fields: [claim_id, supersedes, ext_ref, reason_pass_wrong, amendment, withdraw, "covers_wp (only with downstream_agent: implement)"]
  register_line: "CLAIMS-YAML: <repo-relative claim file>[#<label>,<label>...]"
  ids_command: "python .laiath/scripts/claim_funnel.py ids <task>"
  null_check_files: ".laiath/tasks/<task>/claims/plan-*.yaml"
  ownership_files: ".laiath/tasks/<task>/claims/*.yaml"
  dispatch:
    main: "any type except claim-reviewer"
    author: [claim-audit-dispatcher]
    executor: []
    lite-plan: []
    claim-dispatch: [claim-reviewer]
    claim-review: []
    task-audit: []
    option: []
  option_pipeline: "main only; option-scout and option-reviewer are dispatched by main only; a subagent returns its option set and decision to main (option-pipeline.md 'A subagent never runs this command')"
  subagent_detection: "a hook payload is a subagent payload iff it carries agent_id (or a subagent transcript path); agent_type alone is a main session started with --agent"
  migration: ".laiath/scripts/claim_files_migrate.py"
  dispatch_count_cap: none            # no hook counts claim-audit-dispatcher calls, for main or authors
  open_claim_ceiling: none            # no constant counts open claims; C4 is the only count cap on claim state
  c4:
    name: C4_rounds_per_owner
    counts: "open audit debt: rounds charged to claims of the key that are not closed and not transferred"
    release_on: [PASS, REFUTED, DEFERRED, CORRECTED, never-audited-hand-off]   # the close sets the claim's charge to 0 (clamped, runs once)
    transfer: "at a fix link the predecessor's charge is carried by the successor and stays on its key; the successor inherits audit_owner at the link (main when any predecessor's is main); the carried charge is released when the successor's round 1 opens (the cap check counts that release from the charged key), or at the link when the successor is already PASS or in audit"
    declaration_alone_refunds: false
    amend: "keeps the charge; a never-audited release returns only the current revision's rounds"
    key: "(audit_owner, task)"        # task from the declared row; owner keys stay <session>:<agent_id> and <session>:main
    refused_by_cap: [by-id dispatch, round-2 launch]   # never registration; no ceiling orphan is written
    c2: "keyed per owner; a spent C2 lets a counted refusal through with a bypass(<kind>) row; round and round_cap refusals are not counted and never let through; a registration let through is not audited"
  c9:
    name: C9_rounds_lifetime
    value: 24
    counts: "every charged round, keyed (authoring owner at charge time, task); never released; a hand-off moves debt, never lifetime"
    refuses: "a by-id dispatch whose charged audit_owner is an agent key and whose authoring-owner lifetime is at C9"
    main: exempt                      # agent owner keys only; main is never refused; its loops are bounded by C4 debt and the lineage bound
  c5:
    covers: [supersedes, succeeds]
  reserved_constants: [C6_exec_blocks_per_decision]   # read by no hook; a test keeps it unread
  derived_constants: {max_revisions: "1 + C7_amend_cap"}
  end_states: [PASS, REFUTED, DEFERRED, CORRECTED]
  refuted:
    needs_ref: "a ledger row naming the claim id: main's decision row refute (reason required) or the author's closed_disposition refuted row"   # the <repo path>:<line> form is dropped
    only_after: "an audited verdict (FAIL or UNRESOLVED)"
    decidable: "one DECIDABLE tuple, defined in _claim_fold.py and imported by _claim_ladder.py and _claim_stop.py"
    by_author: "grade 1 or 2, non-blocking, own claim"
    by_main: "an audited FAIL or UNRESOLVED of the current revision, refused while the claim blocks its target (blocks_target, as contain and defer); a blocking claim's refute carries containment and revisit texts; INSUFFICIENT answers count as a verdict, NOSEAT does not; a contain key on a refute is refused"
  withdraw:                           # never-judged REGISTERED/PENDING withdrawal
    allowed: "owner == caller and no round of any revision has a verdict (REGISTERED or PENDING)"
    closes: "CORRECTED, cause withdrawn"
    open_round: "voided (round_void); no seat result counts"
    refund: "the unaudited rounds only; an audited round stays charged to C9"
    late_votes: "ignored: a vote on a withdrawn claim's voided round changes no state"
  materiality:
    home: "_claim_schema.is_material, beside classify_redeclaration; the gate, the fold (successor_ok) and the reference model import it; no second definition"
    text: "token Jaccard of normalized texts < 0.9 (lowercase, punctuation stripped, whitespace collapsed)"
    evidence: "the evidence set differs, or an item's evidence_hash differs"
    kind: "claim_kind differs"
    never_material: [evidence order, whitespace, label]
    applies_to: [amend, succeeds, successor decision, new entry vs any claim of the same downstream, judged claims only (closed included; a never-judged (withdrawn) claim is not compared)]
  edit_window:
    only_by: "a registered amend (CLAIMS-YAML: with claim_id and amendment)"
    refused: {PENDING: amend_pending, AWAITING_MAIN-decided-not-fix: amend_decided, closed: closed}
  stale_evidence: "a PASS whose evidence_hash drifted stops standing only until its first allowed downstream dispatch pins it; edits after the pin never revoke it"
  handoff:
    routes: [R1-ceiling, R2-t4, R3-idle-after-report, R4-needs-main, R5-revision-cap, R6-main-stop, R7-timer, R8-hook-rule]
    audit_owner_after: main           # R1-R3, R5-R7: the claim's audit_owner becomes <session>:main, its debt moves to (main, task)
    author_told: "the last author-visible text before the hand-off names it; a hand-off while the author hold is live is printed at the author's next stop"
  handback:                           # hook-annotated per-owner claim summary at hand-back
    writer: "a hook, never the agent: claim-handback-ledger.py on UserPromptSubmit (agent-message, or a completed-agent task-notification) and PostToolUse(Agent) for a completed foreground agent"
    source: "the fold only; the ledger wins over the agent's text (MISMATCH lines)"
    senders: "every sender with a ledger row or a known author type (`author_agents`) with none ([NO CLAIM]); a sender in `audit_agents` gets the dispatcher table only"
    header: "[claim-result] agent <id>: n claims; PASS p, open o; hold <state>; RELIABLE|NOT RELIABLE (<reason>)"
    not_reliable_when: "any owned claim is not PASS (hook-rule DEFERRED counts), or the agent has zero claims"
    per_claim_lines_max: 3
    cap_chars: {PostToolUse: 4000, UserPromptSubmit: 8500, Stop: 6000}   # Stop = min(8500, stop_reason_max_chars)
    agent_field: none                 # no agent-written reliability field
    fallback: "main Stop prints the same header for NOT RELIABLE senders since the last Stop"
    zero_claim: "never allowed; a no-claim statement is itself a claim that needs a verdict"
  step_gate:
    filter_files: ownership_files
    passed_id_files: ownership_files
    null_list_files: null_check_files
    null_list_closed_ok: [PASS, CORRECTED-with-live-PASS-successor, CORRECTED-corrected, REFUTED-with-ref, DEFERRED]
    null_list_dropped: "CORRECTED-withdrawn texts; the all-withdrawn deny is taken across the task's plan claim files"
    step_wait_prints: [by-id dispatch prompt, hold_until]
    deny_names_filter_source: true
    cross_session_pass: deferred      # open finding; trigger: a multi-session task stalls on the null check
  reachability:
    channels: [own card generated block, inject-subagent-context author block, hook deny/NEXT text]
    main_only_files_are_not_a_channel: [CLAUDE.md, AGENTS.md]
    blocks: [author-register, author-return]
    block_budget_bytes: 8500
  rules:                              # rule id -> phrase every author must see in its card block and its injected block
    path: "claims/<agent>-<slug>.yaml"
    cap: "batch_cap"
    register: "CLAIMS-YAML:"
    retry: "CLAIM-BLOCKS:"
    cite: "claim_ids:"
    downstream: "downstream_agent"
    hold: "hold_until"
    c4: "open audit debt"
    c9: "C9_rounds_lifetime"
    c8: "C8_author_hold_ceiling"
    handoff: "re-audit owner: main"
    refute: "REFUTED"
    result: "NOT RELIABLE"
    material: "not_material"
    edit: "amend_pending"
    hierarchy: "launch only claim-audit-dispatcher"
    option: "option-scout and option-reviewer are main-only"
```

Mode: the claim scope (every technical task registers at least one claim, every author agent registers at least one claim) and every clause below apply when the effective claim-audit mode is `full`. The mode is resolved by `_claim_ledger.claim_mode`: env `LAIATH_CLAIM_AUDIT` first, then the first non-blank line of `.laiath/.claim-audit-mode`, else `off`. A headless run (`LAIATH_HEADLESS_GOAL=1`) is not a trigger. `full`, `1`, `true`, `on`, `yes` mean full; `off`, `0`, `false`, `no` mean off; any other value or an unreadable setting means off. In `off` every claim gate passes silently (exit 0, empty stdout), open holds are released, and no claim text is injected or asked of agents. Only the user sets the mode (`claim_funnel.py mode <off|full|unset>`).

## Clauses

1. **One path for every author, main included.** An author writes its claims to `<task>/claims/<agent>-<slug>.yaml`
   (`<agent>` = its own agent type, `main` for the main thread; `<slug>` = `[a-z0-9-]+`, chosen by the author, readable in denies).
   One file holds one registration batch (at most `batch_cap` entries). A label is unique among the non-closed claims of one owner across all its batch files; a file that reuses such a label for other content is an amend of that claim and needs its `claim_id` and an `amendment` (clause 17); a new claim takes a label no open claim of the owner holds. An entry without a label gets the label `claim-<k>-<8 hex of the sha1 of its normalised text>`. A new batch is a new file; an amendment edits the same
   file and is registered by sending it again (clause 17). No other claim file location exists; no agent has another format or another register route; an inline JSON entry array is accepted only as a parser input and, when the call names its task, the registering gate (dispatch gate or the register gate's stop registration) files it back to `<task>/claims/<caller>-inline-<first cid>.yaml`; an inline batch that names no task is a session claim that holds every dispatch of its downstream type in its session.

### Claim artifacts

Derivation: every path literal, `os.path.join` and write call in `_claim_*.py`, `claim-*.py`, `_hook_errors.py`, `claim_funnel.py`. Retention: no claim hook deletes any artifact below (the only deletions are the drain temp file `_claim_ledger.py:713`, the key temp file `:273`, and `claim_funnel.py flag off` removing an emptied A11 at `claim_funnel.py:741`); `.laiath/tasks/` is gitignored (`.laiath/.gitignore:27`), and `.laiath/.claim-ledger/` and `.laiath/.claim-gates-off` too (`.gitignore:85-86`).

No hold state file exists: holds are folded from ledger rows at each call. The one counter file is A9. The chain-break fail-open count `n` is read from that file and raised once per call (`_claim_ledger.py:865-875`); the `chain_break_failopen` ledger rows only act as a fallback and a floor (`:876-879`). `release_after` (C3 for the main stop, C8 for the author hold) is a release above the cap (`:880`): for `cap < n <= cap + release_after` the gate denies, and for `n > cap + release_after` it allows and records one `chain_break_failopen` hook_gap row; with no `release_after` it denies on every call above the cap. It counts nothing from rows.

| # | artifact | path pattern | lifecycle / state | writers (when) | readers (when) | write conflict and guard | consumers (per entry) | retention | code |
|---|---|---|---|---|---|---|---|---|---|
| A1 | claim batch file | `<task>/claims/<agent>-<slug>.yaml`; `<caller>-inline-<cid>.yaml` (inline file-back); `<agent>-legacy.yaml` (migrated); `main-legacy-<name>.yaml` (unprefixed `claims/<name>.yaml` moved, ids kept) | written by the author; `claim_id` stamped at registration; amended in place and re-sent (clause 17); an old batch keeps counting (plan files stay in the null set) | author Write (prefix = caller, `plan-write-gate`); `persist_batch` stamps `claim_id` under A3 (dispatch gate on `CLAIMS-YAML:`; register gate at author stop); inline file-back; `claim_files_migrate.py` once | dispatch gate `CLAIMS-YAML:` parse (registration); register gate (author stop); step gate own and null sets (each `implement`/kernel dispatch); `claim_funnel.py standing/check-yaml/ids` (on demand) | author edit vs stamp, two stamps: A3; a foreign prefix denied at write and refused at registration | see A2 | task dir lifetime | stamp `claim-dispatch-gate.py:308-311`, `claim-author-register-gate.py:809-812` (`stamp_yaml_claim_ids` then `IO.replace_text` via `_claim_register.persist_batch:624`, `_claim_register.file_inline_batch:656-737` with `os.open` at `:714`; `:193-217` is the transcript scan for written batch paths, not a stamp); step read `_claim_step.py:272-300`, `_task_marks` `:475-558` |
| A2 | entry fields of A1 | one YAML list item | per field; only `claim_id` is hook-written | author; hook: `claim_id` | as A1 | as A1 | `claim`: reviewer block, materiality; `label`: stamp anchor, `#labels` selection, `ids`; `claim_kind`, `evidence`: reviewer block, materiality, `evidence_hash`, `pass_pinned`; `criticality`, `irreversible_downstream`: fold blocking, contain/defer offer; `downstream_agent`: hold and ticket type; `covers_wp`: covers gate (§3.19); `claim_id`: standing, cited ids; `supersedes`, `reason_pass_wrong`, `amendment`, `withdraw`: gate registration (§3.9, §3.14); `succeeds` is no entry field: the gate computes it (`succ_of`) into the `declared` row only, and an entry carrying it is refused as an unknown field; `ext_ref`: the dispatch gate reads the named other-session target at registration (`claim-dispatch-gate.py:289-292`), and the fold allows one successor per target (`_claim_fold.py:204`, `:1051-1055`) | with A1 | `_claim_schema.py` entry check |
| A3 | batch lock (new) | `<task>/claims/.lock` | empty flock file, created on first stamp | `_claim_register.persist_batch` | same | the lock itself (§3.7) | none (mutual exclusion only) | stays | `_claim_register.py:584-652` |
| A4 | session ledger | `.laiath/.claim-ledger/<session>.jsonl` | append-only, hash-chained, sealed when a key exists | `_claim_ledger.append` / `transact` (every claim gate: S1 dispatch, S2 recorder, S3 author hold, S4 step, S5 main stop, S7 pass, hand-back, write observer) | `Fold` (every gate call); `claim_funnel.py` (`:5`, `:500`); `telemetry_forensics.py:931` | concurrent hooks: A5 | each row kind: the fold (states, debt, holds, budgets) | indefinite | `_claim_ledger.py:532-547`, `:587`, `:771` |
| A5 | session lock | `.laiath/.claim-ledger/<session>.lock` | flock file | `_claim_ledger._Lock` | same | lock timeout fails open, row spooled to A7 (carries wait and holder-site telemetry) | none (mutual exclusion) | stays | `_claim_ledger.py:532`, `:769` |
| A6 | chain anchor | `.laiath/.claim-ledger/<session>.anchor` | replaced after each append; mirrors the tail row (`sf`, `ah` when sealed) | `_claim_ledger` under A5 | chain verify at read | under A5 | chain-break detection | stays | `_claim_ledger.py:306`, `:473`, `:925-933` |
| A7 | gap spool | `.laiath/.claim-ledger/gaps.jsonl` | append up to 1 MiB; drained into A4 as `hook_gap`/`lock_timeout` rows | `_claim_ledger._gap` (append failure, import failure); register gate import-failure exit | drain (`_drain`, next transact); dedupe check; `claim_funnel.py` spool view | append-only with size cap; drain moves it to a temp file and puts back unmoved lines | each line: one ledger row after the drain | until drained | `_claim_ledger.py:37`, `:144`, `:411`, `:669-738`; `claim-author-register-gate.py:75-81`; `claim_funnel.py:1118-1122` |
| A8 | reviewer block file | `.laiath/.claim-ledger/blocks/<session>/<cid>.txt` | whole-file replace at each registration or amendment: holds the current revision's block | `_claim_render.write_block_files` (dispatch gate, register gate, after the ledger append) | `claim-audit-dispatcher` (Read by `CLAIM-BLOCKS:`); `claim_funnel.py ids --prompt` | one writer per cid revision; replace is atomic (`IO.replace_text`) | the reviewer seats' prompt | session dir kept | `_claim_render.py:173-183`; `claim-dispatch-gate.py:304`; `claim-author-register-gate.py:804` |
| A9 | chain-break fail-open counter | `<seal-key dir>/sessions/<sid>.<roothash8>.failopen` (outside the repo) | `{"n": k}`, k <= `chain_break_failopen_max` | `_claim_ledger` at a chain break | same, at the next chain break | replace | the bounded fail-open | stays | `_claim_ledger.py:815`, `:824-830`, `:873` |
| A10 | seal keys | `<project root>/.laiath/.claim-audit/seal.key`; `<project root>/.laiath/.claim-audit/sessions/<sid>.key`; override env `CLAIM_AUDIT_SEAL_KEY_FILE` | created once (0600, dirs 0700), never rewritten | `claim-seal-key-provision.py` (SessionStart startup/clear) via `load_key(create=True)` | `_claim_ledger` seal and verify (every append, every read); `claim-integrity-guard.py` protects it | O_EXCL temp file then link | the seal of A4 and A6 | never deleted | `claim_schema.json:86`; `_claim_ledger.py:181`, `:190-217`, `:261-262` |
| A11 | kill switch | `.laiath/.claim-gates-off` | slice lines with expiry (§3.21): user-only interactively; a headless run's agent writes them through the allowed `flag <slice> --minutes N --reason` call (not S6, not `*`), each leaving a `bypass` row in `.laiath/.option-pipeline/gate/<session_id>.approvals.jsonl` | the user via `claim_funnel.py flag` / `flag off`, or the user's approve answer written by `claim-bypass-approval.py`; in a headless run (`LAIATH_HEADLESS_GOAL=1`) also the agent via the `flag` call alone (direct file writes, `CLAIM_GATE_BYPASS` and `mode` stay denied) | every claim gate at call time; integrity guard | single user writer; replace | each line: one bypass slice (`bypass(flag-*)` rows) | until expiry or `flag off` (an emptied file is removed); gitignored (.gitignore:86) | `claim_funnel.py:717-742`; `_claim_ledger.py:956`; `_claim_integrity.py:210` |
| A11b | claim-audit mode file | `.laiath/.claim-audit-mode` | one word (`full`, `1`, `true`, `on`, `yes` or `off`, `0`, `false`, `no`; any other word means off), no expiry | the user via `claim_funnel.py mode <off\|full\|unset>` (`unset` removes the file); never an agent | every claim gate shell, `kill-switch-notice.py`, `session-start.py`, `inject-subagent-context.py` via `_claim_ledger.claim_mode`; integrity guard (protected, with env `LAIATH_CLAIM_AUDIT`) | single user writer; replace | the effective mode: an `audit_mode {mode, source}` ledger row once per session when it changes, and for `off` `hold_expired {cause: mode_off}` + `gate_released` rows for open step holds | until `mode unset`; not expiring | `claim_funnel.py:737` (`mode_write`); `_claim_ledger.py:1103-1146`; `_claim_integrity.py:86`, `:214` |
| A12 | hook error log | `<task>/hook-errors.jsonl`, else `.laiath/.hook-errors.jsonl` | append | `_hook_errors` (any hook error) | `validation_status.py:3144`; `telemetry_forensics.py:927` | append | each line: one hook-error item | indefinite | `_hook_errors.py:140-146`; `_claim_author.py:65`, `:383` (never a `corrected` ref) |
| A13 | telemetry mirror | `telemetry_local/events.ndjson` or `.laiath/telemetry/events.ndjson` | append; mirror only, the ledger is the record | `_claim_ledger` mirror, `_hook_errors` | telemetry tools; V-A3 canary | append; a failed write is only noted | `claim.*` events | indefinite | `_claim_ledger.py:593-645`; `_hook_errors.py:185-241` |
| A14 | hook message detail and repeat state | `.laiath/.option-pipeline/hook-detail/<hook>-<kind>.md`; `.laiath/.option-pipeline/hook-repeat/<hook>.json` | detail: replaced per long message; repeat: at most `REPEAT_KEYS_MAX` keys | `_claim_schema` message shaper; `_hook_errors` repeat check | the agent that reads the `DETAIL:` path; the repeat check | replace | first-vs-repeat denial text | indefinite | `_claim_schema.py:1211-1229`; `_hook_errors.py:301-329` |
| A15 | `claim-decisions` block (not a file) | a fenced block in main's reply | one per main stop reply | main | `_claim_ladder._first_block` at main stop | n/a | each `claim_followups` record: one ledger decision row | the reply | `_claim_ladder.py:8`, `:27`, `:89`; `claim-main-stop.py:6` |
| A16 | read-only inputs (written by the CLI or task tools) | the session task pointer (`.laiath/.sessions/<sid>.task`; legacy `.laiath/.current-task` only without a sid); `<task>/task.json`; `<task>/subtasks.json` (legacy `Claim.task is None` foreign-task fallback only); `~/.claude/projects/<proj>/<session>/subagents/agent-<id>.jsonl` + `.meta.json` | not claim artifacts | Claude Code, `task.py` | task resolution (`.current-task`, `task.json`), lazy legacy foreign-task agent lookup (`subtasks.json` when a blocker lacks `Claim.task` and `.current-task` has no claim file yet), agent type and reconcile of lost seats | n/a | task dir; `agent_calls`; `agentType` | n/a | `_claim_step.py:350`, `:435`, `:545-557`, `:569` (`.current-task` and legacy `subtasks.json` readers live only in `_claim_step.py`, removed from dispatch/register gates); `_claim_integrity.py:1391`; `_claim_ledger.py:1343-1350`; `_claim_stop.py:103-118` |
| A17 | retired | the retired top-level claim file (`<task>/claims.<ext>`), `<task>/claims-<agent>.yaml`, the retired per-task and per-batch id map JSON files, unprefixed `claims/<name>.yaml` (moved to `claims/main-legacy-<name>.yaml`) | none after migration | `claim_files_migrate.py` only (moves or deletes) | none | n/a | none | deleted on migration | id map writers deleted (`claim-dispatch-gate.py`, `claim-author-register-gate.py`) |
| A18 | async agent-type map | `.laiath/.claim-ledger/agent-types.<session>.json` | JSON `{agent_id: subagent_type}` (at most `AGENT_TYPES_MAX = 200` entries, 64 KiB read cap), replaced on `PostToolUse(Agent)` `async_launched` | `claim-handback-ledger._write_agent_type` (`PostToolUse(Agent)` `async_launched`) | `claim-handback-ledger._read_agent_types` (`UserPromptSubmit` `<agent-message>` or `<task-notification>`) | atomic `IO.replace_text`; bounded to 200 entries | each entry: resolves sender `subagent_type` for `[NO CLAIM]` and `audit_agents` filtering | session dir lifetime; gitignored (.gitignore:85) | `claim-handback-ledger.py:108-140` |
2. **Prefix equals caller.** An agent may create or edit only claim files whose prefix is its own type. The write gate enforces it
   for the agents it gates; `claim-author-register-gate.py` and `claim-dispatch-gate.py` refuse a `CLAIMS-YAML:` line whose file prefix
   differs from the caller (main = `main`), for every caller.
3. **Register.** The author makes the dispatcher call itself: `Agent(subagent_type="claim-audit-dispatcher", prompt="CLAIMS-YAML: <path>[#labels]")`.
   The dispatch gate registers the batch, stamps `claim_id` into that file under the per-task claim lock, and rewrites the call so the
   dispatcher launches the reviewers. When the call is not rewritten, the gate's reply carries the id-only dispatch prompt, sent once,
   unchanged. When the author stops having written a file and made no call, the stop hook registers that file's new entries and replies with the same prompt; an entry that names a claim by `claim_id` (an amend or a `withdraw`) is never applied by the stop hook: it is applied only by a `CLAIMS-YAML:` call through the dispatch gate (clause 17), which the author sends itself. These are retries of the same path for every author alike, not alternative pipelines.
4. **Ids.** Claim ids are assigned by the hook and read back from the stamped file or `claim_funnel.py ids <task>`; no id map file exists.
5. **Readers.** One discovery function (`_claim_register.task_claim_files`) serves the step gate (including `_task_marks`), `claim_funnel.py`, the reference model and the write gate. The blocking
   filter and the cited-PASS-id lookup read every `claims/*.yaml` of the task (a PASS registered from any author's file counts when cited)
   and scope claims carrying a non-empty `Claim.task` in O(1) directly against the resolved task directory(s) (preserving any `claim_id` stamped into the task's `claims/*.yaml` for cross-task `same` label reuse); when the current task has no claim file yet, `_foreign_scope` keeps the same O(1) `Claim.task` check with zero sibling-dir disk I/O and lazily scans `.laiath/tasks/*` and `.laiath/tasks/archive/*` (via `task_claim_files` plus guarded legacy top-level YAML and `subtasks.json`, skipping D-11 no-claim boilerplate text comparison) only for legacy rows where `Claim.task is None`;
   the null list (F-10: every listed text needs an accepted end, empty-file deny) reads `claims/plan-*.yaml`; a text is satisfied by
   a live PASS, a CORRECTED claim whose successor chain ends in a live PASS, a REFUTED claim with its `ref` (clause 16), or a DEFERRED
   claim. Every step-gate deny names the files it filtered by (or "no claim file: every claim of this session counts",
   or the other task the session pointer names (when the session pointer is readable, the gate keeps only the task of the dispatch's `WP-BRIEF:` line; session-first resolution), including `(<session pointer>, no claim file; foreign-task claims excluded)` when `_foreign_scope` is active).
   Audit cost (adaptive seats): a round launches `quorum` reviewer seats first (`seat_policy` in `claim_schema.json`) and a further seat only for a critical or irreversible claim or after two seats disagree; the dispatcher cannot see criticality, so a critical claim whose first two seats agree closes without a third seat (known limit, follow-up). A hold-type dispatch receives one injected `Claim gate:` line naming the standing ids to cite. Mechanism: `docs/harness/claim-audit-hook-gate-mechanism.md`.
6. **Claim roles and author set.** Membership is decided by role only (`claim_role:` in each `.claude/agents/*.md` front matter); a card's `tools:` line is never evidence of its role, and grants and launch limits follow `claim_roles` above (membership -> tools/limits, never tools -> membership).
   An agent is an author (`claim_role: author`) when its output carries a conclusion (a design, a root cause, a verdict, a finding, a fact card, a ranked measurement) that a gated executor dispatch or a later decision of main relies on without re-deriving it. It is not an author when it (a) executes a fully specified instruction and reports raw output (`executor`), (b) is the independent check: of claims (`claim-dispatch`, `claim-review`) or of the finished task (`task-audit`), whose independence the claim pipeline exists to supply, or (c) proposes or reviews options inside main's option pipeline, whose record is main's (`option`), or (d) runs only on lite tasks, where claim audit is always off (`lite-plan`: `plan-lite`, decision d-plan-lite-not-author).
   Borderline card (a mixed role): the plan of the task that adds or changes the card classifies it by these criteria and records a decision `claim_role of <agent>`; a tie goes to `author` (a missing claim is the gap this rule closes; an extra claim costs one registration). No default: a card without a valid `claim_role` fails the totality test (`core_gates/test_claim_role_totality.py`).
   Decisions: `check` = `author` (`d-check-author`: its review verdicts, `wp/FIX<n>.md` briefs and `gate-results:` are conclusions that `implement` (gated) and the finish gate act on; it reviews code, it is not the independent claim check, which is `claim-review`). `task-done-audit` = `task-audit`, non-author (`d-tda-task-audit`: it is the terminal independent verification, cold start, no context; its report is read by main and the user, no gated dispatch consumes it, and a finding that leads to work is re-derived and claimed by the author that acts on it (`plan`, `check`, `debug`); routing the independent check through the claim pipeline would audit the auditor, and Step A already forbids it to launch the dispatcher (`audit-recursion-guard.py`); revisit trigger: its findings become sole premises gating an executor).
   `author_agents` above (the `author` cards) is identical in `claim_schema.json`, the SubagentStop matchers of `.claude/settings.json`, `gen_claim_text.py` targets, the agent cards and CLAUDE.md. Every `author` has `Agent` and `Write`; executors (`implement`, `runner`, `executor`, `kernel-implement`; the claim role shares its word with the agent `executor`, see `docs/harness/executor-vs-runner.md`) have no `Agent` (with `Write` as a job grant where needed) and do not author claims (their design premises belong to the author that dispatched the design); `claim-dispatch` has `Agent` and no `Write`; `claim-review`, `task-audit` and `option` have neither.
7. **Dispatch hierarchy** (`audit-recursion-guard.py`): only `claim-audit-dispatcher` launches `claim-reviewer`; the dispatcher launches
   nothing else; reviewers and `task-done-audit` launch nothing; no audit role launches the dispatcher; an author subagent launches only the
   dispatcher; every other subagent launches nothing. Main launches any type except `claim-reviewer`.
8. **Option pipeline.** Only main runs `/laiath:option-pipeline` (dispatches `option-scout` / `option-reviewer`); a subagent records its own
   decision with `decide.py record` or returns the option set to main. Authors therefore have no option-pipeline dispatch exception, and the
   hierarchy text in every author card, the Step E deny text and the guard docstring name `option-scout` and `option-reviewer` as main-only.
9. **Fail mode.** The guard fails closed for a payload that carries `agent_id` (a subagent) when its own evaluation raises, and fails open
   with a visible HOOK-ERROR for main or an unreadable payload.
10. **Migration.** A task dir created before this design is migrated once by `claim_files_migrate.py <task>|--all` (moves the old
   top-level plan claim file to `claims/plan-legacy.yaml`, old per-agent files to `claims/<agent>-legacy.yaml`, an unprefixed `claims/<name>.yaml` (no agent prefix) to `claims/main-legacy-<name>.yaml`, deletes old id map files;
   claim ids are kept because the ledger keys claims by id and text, not by path). An unmigrated task holds implement as a null plan claim,
   with the migration command in the deny text.
11. **No dispatch-count cap, no open-claim ceiling.** No hook counts `claim-audit-dispatcher` calls, for main (alive the whole task) or for
   an author. No constant counts open claims. The count caps on claim state are C4 (open debt) and C9 (lifetime, agent owners only).
12. **C4 = open audit debt; C9 = lifetime rounds.** Every charged round adds 1 to the debt of `(audit_owner, task)` (task from the
   declared row) and 1 to the C9 lifetime count of `(owner, task)` (authoring owner at charge time). A claim's charge is released, and set to 0, when the claim closes
   (PASS, REFUTED, DEFERRED or CORRECTED, by any cause) or is handed off never audited (then only the current revision's rounds); it is
   transferred when a successor's round 1 opens (at a fix link the predecessor's charge is carried by the successor and stays on its key; the successor inherits audit_owner at the link, main when any predecessor's is main; the carried charge is released when the successor's round 1 opens, the cap check counting that release from the charged key, or at the link when the successor is already PASS or in audit; a claim closed CORRECTED as a fix's predecessor passes its charge to the successor instead of releasing it). A declaration alone never releases. C4 refuses a by-id dispatch or a round-2 launch (`round_cap`); C9 refuses
   a by-id dispatch whose charged `audit_owner` is an agent key and whose authoring-owner lifetime is at C9 (`lifetime_cap`); main is exempt from C9 (counted on the authoring owner; refused only when the charged audit_owner is an agent). The C9 count is keyed by the claim's authoring `owner`
   recorded on the charge at charge time, so a hand-off to main moves debt but never lifetime and cannot launder rounds; the refusal applies
   only when the charged `audit_owner` is an agent key. Registration is never refused for a count, no ceiling
   orphan is written, and C2 is keyed per owner: a spent C2 lets a counted refusal through with a `bypass(<kind>)` row; `round` and `round_cap` refusals are not counted and never let through; a registration let through is not audited. An owner retires its own claim that no round
   ever judged (REGISTERED or PENDING) with `withdraw: {reason}` in an entry of its claim file sent by `CLAIMS-YAML:` (CORRECTED, cause
   `withdrawn`): the open round is voided, only the unaudited rounds are refunded, and a late vote on the voided round changes nothing. A claim that carries a predecessor's charge cannot be withdrawn. C5 covers
   `supersedes` and `succeeds` chains; `C6_exec_blocks_per_decision` is reserved (read by nothing); `max_revisions` = 1 + C7.
   Invariants: I1 debt equals the sum of charges and carried charges of the key's open claims; I2 lifetime only grows, and an agent-charged round never takes it above C9; I3 debt <= C4 after
   every event; I4 a release happens at a close, a successor round opening, or a never-audited hand-off (`release_on` at `:71`; clause 12 at `:233`); I5 rounds per lineage <= (1 + C7) x 2 x (C5 + 1);
   I6 when debt == C4 the fold offers at least one decision whose execution lowers or transfers the debt (refute, contain/defer,
   withdraw, or a fix successor); I7 after an amend a never-audited release returns only the current revision's rounds.
13. **Hand-off to main.** A claim leaves its author only by a hook (routes R1-R8 below); the author never chooses it. On R1-R3 and R5-R7 the
   fold sets the claim's `audit_owner` to main (`<session>:main`) and moves its debt to `(main, task)`; every later round (re-audit, a
   fix-full successor) is charged to `audit_owner`; a successor's audit_owner is inherited per clause 12. The authoring `owner` is kept (prefix rule, dispositions). R4 creates no claim (main registers
   the names under its own key); R8 closes the claim DEFERRED(hook-rule), released. T1 does not fire while the author hold is live.
   | route | trigger | state |
   |---|---|---|
   | R1 ceiling | the stop after `C8_author_hold_ceiling` counted blocks | FAIL/UNRESOLVED -> AWAITING_MAIN(handed) |
   | R2 t4 | own round PENDING >= T4_author_wait_s | as R1 |
   | R3 idle-after-report | handback delivered, no running child, round seatless or still open, or a claim REGISTERED or UNRESOLVED | as R1 |
   | R4 needs-main | the return names claims no ledger row registered | none; main registers |
   | R5 revision-cap | an amendment past `C7_amend_cap` | AWAITING_MAIN(revision-cap) |
   | R6 main-stop | main Stop, owner hold not live, FAIL (grade >= 2 or blocking) or UNRESOLVED | AWAITING_MAIN(handed-main) |
   | R7 timer | FAIL/UNRESOLVED idle T1 | AWAITING_MAIN(handed-timer) |
   | R8 hook-rule | FAIL grade 1 non-blocking, at main Stop or T1 | DEFERRED(hook-rule) |
   The author is told: the last held block before R1, the `author-round-open` block before R2 and the `rev_exhausted` deny (R5) name the
   hand-off and "re-audit owner: main"; a hand-off while the author hold is live (R5, R7) is printed at the author's next stop; R3, R6 and R8 happen
   after the author's last turn and are named in its card. Main is told at its next Stop, with the route and "re-audit owner: main".
14. **Step gate.** A blocking claim for the dispatch's type that is REGISTERED, PENDING, FAIL, UNRESOLVED, AWAITING_MAIN or ORPHANED holds the
   dispatch when that type holds (one of `hold_types`) and the claim is in the task's scope (matching `Claim.task`, stamped `claim_id`, own claim text, or taskless `Claim.task == ""`; foreign-task claims are excluded via `Claim.task` in O(1) or lazily via `_foreign_scope` when `Claim.task is None` and the current task has no claim file yet); `step_wait` prints the by-id dispatch prompt of each REGISTERED blocker and its `hold_until`, to main and to subagents alike.
   A reversible hold ends at `hold_until` (T3 from the first deny) or when the claim closes; an irreversible one stays until it closes.
   Once T3 drops a step (STEP-DROPPED), contain and defer are offered for that claim. The first allowed dispatch that stands on a PASS
   pins it (clause 17). A PASS from an earlier session does not stand in a new session (deferred, clause 5 `cross_session_pass`). For `implement` in a task whose claims carry `covers_wp`, only a positive brief's `## Claims` cites; the `claim_ids:` header is not accepted there.
   Without `covers_wp`, one PASS stands for every dispatch of its downstream type; add `covers_wp` to bind a PASS to one brief.
15. **Reachability.** Every claim rule an author must follow reaches it through its own card (the generated `author-register` and
   `author-return` blocks) and its injected subagent context (the same `author-register` text), and every deny or block text is
   self-sufficient (it never sends the agent to CLAUDE.md or AGENTS.md, which a subagent is not guaranteed to load). An instruction that
   exists only in a file the agent does not receive is a harness defect, never the agent's fault.
16. **End states.** A claim ends PASS, REFUTED, DEFERRED or CORRECTED (`CLOSED`). A FAIL verdict is a valid, valuable outcome and never
   needs a re-audit of the same id; `re-audit` stays limited to never-audited claims. REFUTED records "this claim is false" with a `ref`
   (a ledger row naming the claim id: main's `decision` row `refute` with a reason, or the author's `closed_disposition` row `refuted`;
   the old `<repo path>:<line>` form is dropped), set only after an audited verdict: the author sets it with the
   return disposition `refuted` for its own grade 1 or 2 non-blocking FAIL; main sets it with the decision `refute` for any audited FAIL or
   UNRESOLVED. REFUTED joins `CLOSED` in the author hold (not outstanding), the one `DECIDABLE`
   tuple (defined in the fold, imported by the ladder and the stop hook), main-Stop S3, the gate's `closed` refusal, the step release (like every closed state) and an F-10 REFUTED branch that reads the fold, all in one change. The null check (clause 5)
   accepts it with its `ref`; the pass gate S7 accepts only a cited live PASS.
17. **Editing and correcting a claim.** A registered claim changes only through a registered amend (`CLAIMS-YAML:` with `claim_id` and
   `amendment`), until C7. A PENDING claim's amend is refused `amend_pending` (the round is not voided); an AWAITING_MAIN claim with a
   decision other than `fix-*` is refused `amend_decided`; a closed claim is refused `closed`. A direct file edit with no amend is a
   text no claim holds, so the null check denies it. An amend, a `succeeds` successor, a `successor=` decision and a new entry must be
   material against the claim it replaces or copies when that claim was judged (closed claims included; a never-judged (withdrawn) claim is not compared, so a withdrawn text may be re-raised unchanged): token Jaccard of the normalized texts < 0.9, or a changed
   evidence set or `evidence_hash`, or a changed `claim_kind`; evidence order, whitespace and the label never count; the one test is
   `_claim_schema.is_material` (beside `classify_redeclaration`), imported by the gate, the fold and the reference model. A non-material
   entry is refused `not_material` naming the claim. A successor's reviewers see the predecessor's findings. A PASS whose evidence file
   changed after registration (`evidence_hash` drift) does not stand at the null check or S7 until a downstream dispatch has been allowed
   on it; that first allow pins the PASS, so the executor's own edits never revoke it. Repair of a drifted unpinned PASS owned by another agent: `supersedes` is refused `supersedes_not_yours`, so declare a new claim under a fresh label (the schema's `supersedes_not_yours` fix text); main supersedes only its own PASS. The F-10 null check over `claims/plan-*.yaml` (`_claim_step._yaml_claim_gaps`) is the exception for a `design_premise` PASS: the edit that delivers its premise changes its evidence, so the drift does not remove its standing there; a PASS with `downstream_agent: none` is the same exception: no dispatch type can cite or pin it, so its drift never revokes it there (it still needs a PASS). A claim cites no append-only ledger or growing file (`check-verdicts.jsonl`, `events.ndjson`, `*.jsonl`) as evidence; cite a frozen copy under `<task>/scratch/` or a `cmd:` item that prints the fact. Every other case, and S7, keep the rule above.
   The amendment form is block-form: under the claim entry write `amendment:` containing `reason:` (a one-line value is refused); an amend counts against `C7_amend_cap` per claim, and a stop held `C8_author_hold_ceiling` times releases the claims NOT-PASS to main.
   A hand-back or stop before the required steps are complete (no claim registered, an audit round open, a claim not PASS below the ceiling) is denied or held with one correction naming the missing step; the C10 deny cap then lets the hand-back through and the next stop for those ids is plain (the claims go to main as NOT-PASS, R1 semantics). A launched-child wait is answered by `subagent-live-gate.py` alone, and the hold anchors its time on its own row store while the hand-back gate, being stateless, has no launch time to anchor on (the two differ by design).
18. **Hand-back result.** What main sees about an agent's claims is written by a hook from the fold, never by the agent:
   `claim-handback-ledger.py` appends, on the agent-message and the completed-agent task-notification `UserPromptSubmit` and on `PostToolUse(Agent)` for a completed foreground
   agent, a header `[claim-result] agent <id>: n claims; PASS p, open o; hold <state>; RELIABLE|NOT RELIABLE (<reason>)` and at most 3
   lines per claim: `[PASS]` names what was verdicted (seats, round, revision, the verified text clipped, the first evidence items, one
   confirmer reason); every other state has its own marker and its next action (`[FAIL grade g]`, `[UNRESOLVED]`, `[INTERIM]`,
   `[NOT AUDITED]`, `[AWAITING_MAIN]`, `[ORPHANED]`, `[DEFERRED]`, `[CORRECTED]`, `[REFUTED]`, `[NO CLAIM]`). The ledger wins over the
   agent's text (`MISMATCH:` lines); output is capped per channel: 4,000 characters on PostToolUse, 8,500 on UserPromptSubmit, and 6,000 (`min(8500, stop_reason_max_chars)`) on the main-Stop fallback (non-PASS first). A zero-claim return is never allowed: a "no
   claim" statement is itself a claim that needs a verdict, and a known author with no row gets `[NO CLAIM]` and NOT RELIABLE. The author
   is told at the `C8_author_hold_ceiling`-th held block that its return will be marked NOT RELIABLE. The main Stop prints the same header
   for NOT RELIABLE senders since the last Stop (fallback while the live firing is unproven, canary V-A3). No agent-written `reliability` field exists. The main-Stop fallback blocks once per (owner, end state) for FAIL, UNRESOLVED, AWAITING_MAIN, ORPHANED and NO CLAIM.
