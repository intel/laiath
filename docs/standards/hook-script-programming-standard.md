---
standard_id: SID-009
name: hook-script-programming-standard
description: >
  Governs the JSON input and output schema, exit-code semantics, and output-routing contract for
  Claude Code hook scripts, so a hook script's actual behavior matches its author's intent and no
  output is silently misrouted or dropped.
load_conditions: >-
  Read when authoring a new Claude Code hook script (`command`, `http`, `mcp_tool`, `prompt`, or
  `agent` handler type) or auditing an existing one, or when registering a hook in `settings.json`.
  Applies to `.claude/hooks/**/*`, `.claude/settings.json`, `.claude/settings.local.json`, and any
  file implementing a Claude Code hook handler.
---

# Hook Script Programming Standard

> **CRITICAL-GATE — Stdout must be clean, correctly nested JSON, or the output silently fails to
> arrive.** Before shipping any hook script, confirm two things about its stdout on a real run: (a)
> stdout contains only the JSON payload — no debug `echo`, no shell-profile banner text, nothing
> before the opening `{` or after the closing `}` — and (b) every event-specific field
> (`permissionDecision`, `additionalContext`, `updatedInput`, and so on) is nested inside
> `hookSpecificOutput`, never written at the top level. Violating either produces a silent failure
> with no error surfaced anywhere a normal session shows: leading text before the JSON makes Claude
> Code treat the *entire* stdout as plain text on exit 0 (the JSON is discarded, and nothing appears
> in the transcript — only the debug log records the parse attempt); a field placed at the wrong
> nesting level still parses as valid JSON, so schema validation passes, but Claude Code silently
> drops the misplaced field with no error at all. Satisfied-state signal: piping the hook's actual
> captured stdout through a JSON parser (`jq .` or `python -m json.tool`) succeeds with zero leading
> or trailing bytes outside the object, and grepping the parsed structure confirms every
> event-specific field lives under the top-level `hookSpecificOutput` key, verified against `§2`
> and `§3` below.

> **CRITICAL-GATE — Exit code 2 is the only code that blocks unconditionally; no other exit code,
> and no JSON payload alone, can substitute for it.** Before assuming any exit code blocks a tool
> call, a prompt, a stop, or any other blockable action, confirm against `§4`'s decision tree: only
> exit code 2 blocks a blocking-capable event, and it blocks even when valid JSON on the same stdout
> says something else (a JSON `permissionDecision: "allow"` on exit 2 is still a deny). Any other
> non-zero exit code (1, 3, 127, and so on) does **not** block by itself — it produces a
> non-blocking error unless valid, schema-passing JSON is present, in which case the JSON's decision
> fields are honored in full and the exit code is ignored entirely. Treating exit code 1 as "the
> failure code, so it must block" — the conventional Unix assumption — silently fails to block the
> action the script intended to stop. Satisfied-state signal: for every exit code the hook script
> can produce, `§4`'s decision tree correctly predicts the resulting behavior, confirmed by running
> the script directly against a sample JSON input for each exit-code branch and inspecting
> `claude --debug` output for the actual outcome.

> [!IMPORTANT]
> This file governs the general, official-product-level mechanics of *any* Claude Code hook
> script — JSON input and output schema, exit-code semantics, and output routing — per the official
> `hooks.md` and `hooks-guide.md` reference, extracted verbatim (`§1`-`§7` add no prescriptive
> guidance; `§8` and `C-HK16`..`C-HK23` are the LAIATH message contract). This file is self-sufficient for a normal authoring or audit pass — do NOT load
> `CHANGELOG.md` or `docs/standards/changelog-archive/` during such
> a pass. Load them only when (a) explicitly asked to explain why a rule exists, or (b) performing
> a meta-review of this file's own amendment history.

______________________________________________________________________

## § 0 — Document Index

| Section | What it covers | Read when |
| --- | --- | --- |
| **§ 1 — Hook Events Glossary** | Every hook event, when it fires, and matcher applicability | Identifying which event a hook should register under |
| **§ 2 — JSON Input Schema** | Common fields, per-event fields, and per-tool `tool_input` shape | Reading or writing the JSON a hook receives on stdin |
| **§ 3 — JSON Output Schema** | Universal output fields and per-event decision or context fields | Writing the JSON a hook emits on stdout |
| **§ 4 — Exit-Code Semantics and the Decision Tree** | The consolidated (exit code) × (JSON shape) → behavior mapping | Predicting or auditing what a hook script's exit code and stdout actually do |
| **§ 5 — Output Routing** | Which combinations reach the debug log, transcript, model context, or user, or are dropped | Diagnosing why a hook's output did not appear where expected |
| **§ 6 — `settings.json` Registration Schema** | Matcher syntax, handler fields, exec vs. shell form, timeouts, merge behavior | Registering or auditing a hook's configuration entry |
| **§ 7 — Documented Ambiguities and Version-Gated Behaviors** | Source conflicts, under-documented areas, and the conservative rule to follow for each | Before relying on a behavior this file flags as ambiguous or version-dependent |
| **§ 8 — Hook Message Contract (LAIATH)** | M1-M7 and the 200 B `systemMessage` limit | Writing or auditing what a hook prints |
| **§C — Compliance Checklist** | Machine-walkable checks, each tagged Hard or Soft enforcement | Auditing a hook script or its registration |
| **§P — Prohibited Patterns** | Documented pitfalls, each tagged Hard or Soft, with concrete failure symptoms | Before writing or reviewing any hook script |
| **§R — Remediation Map** | Check-ID → failing pattern → correct fix → fix-owner | When a `§C` check fails |
| **§F — Code of Conduct** | Prescriptive sequence for authoring or auditing a hook script | Starting a new hook script or a compliance pass |
| **§E — Examples** | Correct-vs-incorrect script and registration snippet pairs | When `§C` or `§P` examples are needed |
| **§Z — Closing Gate Digest** | Verbatim restatement of this file's two Critical-Gate clusters | Final check before treating a hook script as complete |
| **§V — Changelog** | Version history | Tracking changes |

______________________________________________________________________

## § 1 — Hook Events Glossary

> [!NOTE]
> Earlier sources of this event list disagreed on the total (38, 33 rows, 32). This standard does not silently pick one number as correct.
> **Conservative rule:** treat the 33-row table below as the authoritative working set for
> authoring or auditing a hook script. If a hook event name is encountered that does not appear in
> this table, do not assume it is unsupported — confirm directly against a fresh read of the
> official `hooks.md` "Hook lifecycle" table or the live `/hooks` command before concluding it is
> missing from this glossary.

| Event | When it fires | Matcher support | Matcher filters on |
| --- | --- | --- | --- |
| `SessionStart` | Session begins or resumes | Yes | How session started: `startup`, `resume`, `clear`, `compact`, or `fork` |
| `Setup` | `--init-only`, or `--init` or `--maintenance` in `-p` mode | Yes | CLI flag: `init` or `maintenance` |
| `UserPromptSubmit` | User submits a prompt, before Claude processes it | No, always fires | — |
| `UserPromptExpansion` | A typed command expands into a prompt, before it reaches Claude; can block the expansion | Yes | `command_name` |
| `PreToolUse` | Before a tool call executes; can block it | Yes | Tool name |
| `PermissionRequest` | When a tool call needs a permission decision | Yes | Tool name |
| `PermissionDenied` | Auto mode denies a tool call, including no-verdict denials | Yes | Tool name |
| `PostToolUse` | After a tool call succeeds | Yes | Tool name |
| `PostToolUseFailure` | After a tool call fails | Yes | Tool name |
| `PostToolBatch` | After a full batch of parallel tool calls resolves, before the next model call | No, always fires | — |
| `Notification` | When Claude Code sends a notification | Yes | Notification type |
| `MessageDisplay` | While assistant message text is displayed | No, always fires | — |
| `SubagentStart` | When a subagent is spawned | Yes | Agent type |
| `SubagentStop` | When a subagent finishes | Yes | Agent type (same values as `SubagentStart`) |
| `TaskCreated` | When a task is created via `TaskCreate` | No, always fires | — |
| `TaskCompleted` | When a task is marked completed | No, always fires | — |
| `Stop` | When Claude finishes responding | No, always fires | — |
| `StopFailure` | When the turn ends due to an API error | Yes | Error type |
| `TeammateIdle` | When an agent-team teammate is about to go idle | No, always fires | — |
| `InstructionsLoaded` | When a `CLAUDE.md` or `.claude/rules/*.md` file loads into context | Yes | `load_reason` |
| `ConfigChange` | When a configuration file changes during a session | Yes | Configuration source |
| `CwdChanged` | When the working directory changes (for example, `cd`) | No, always fires | — |
| `DirectoryAdded` | When a directory is added mid-session via `/add-dir` or the SDK `register_repo_root` | Yes | How the directory was added |
| `FileChanged` | When a watched file changes on disk | Yes — double duty, see `§ 6.2` | Literal filenames to watch |
| `WorktreeCreate` | When a worktree is created (`--worktree`, `isolation: "worktree"`, background session) | No, always fires | — |
| `WorktreeRemove` | When a worktree is removed | No, always fires | — |
| `PreCompact` | Before context compaction | Yes | What triggered compaction: `manual` or `auto` |
| `PostCompact` | After context compaction completes | Yes | `manual` or `auto` |
| `PreModelSwitch` | Before an applied model switch (user- or client-requested); can block | Yes | Canonical name of the target model |
| `PostModelSwitch` | After the session's model changes, including Claude-Code-initiated changes | Yes | Canonical name of the target model |
| `Elicitation` | When an MCP server requests user input during a tool call | Yes | MCP server name |
| `ElicitationResult` | After a user responds to an elicitation, before it is sent to the server | Yes | MCP server name |
| `SessionEnd` | When a session terminates | Yes | Why the session ended |

### 1.1 — Matcher Evaluation Rules

- `*`, an empty string, or an omitted `matcher` field matches every event instance.
- A string containing only letters, digits, `_`, `-`, spaces, `,`, or `|` is treated as an exact
  string, or a list of exact strings separated by comma or `|`. Comma separators require Claude
  Code v2.1.191 or later; hyphens inside the exact-match set require v2.1.195 or later — an older
  version treats a hyphenated name as a regular expression instead.
- Any other character present in the matcher makes the whole string an unanchored JavaScript
  regular expression (`RegExp.prototype.test`).
- `FileChanged` and `StopFailure` use a **narrower** exact-match character set: letters, digits,
  `_`, and `|` only. A hyphen, space, or comma in either event's matcher keeps it on the regex
  path, and only `|` separates alternatives for these two events.
- Adding a `matcher` field to an event with no matcher support (the "No, always fires" rows above)
  is **silently ignored** — the hook still fires on every instance of that event, with no error.
- For most events, the matcher is evaluated against a field in the hook's own JSON input
  (`tool_name` for tool events); for `PreModelSwitch` and `PostModelSwitch` it is evaluated against
  the canonical model name derived from `to_model`.

______________________________________________________________________

## § 2 — JSON Input Schema

### 2.1 — Common Input Fields (Every Event)

| Field | Description |
| --- | --- |
| `session_id` | Current session identifier |
| `prompt_id` | UUID of the user prompt being processed; absent until first user input; requires v2.1.196 or later |
| `transcript_path` | Path to the conversation `.jsonl`; written asynchronously, may lag in-memory state |
| `cwd` | Working directory when the hook fired |
| `scratchpad_dir` | Session's scratchpad directory path; absent if none or unavailable; requires v2.1.257 or later |
| `permission_mode` | One of `default`, `plan`, `acceptEdits`, `auto`, `dontAsk`, or `bypassPermissions`. Manual mode arrives as `default`. Not all events receive this field |
| `effort` | Object `{level: "low" \| "medium" \| "high" \| "xhigh" \| "max"}`. Present for events firing in a tool-use context (`PreToolUse`, `PostToolUse`, `Stop`, `SubagentStop`) when the model supports the effort parameter |
| `hook_event_name` | Name of the firing event |

When running with `--agent` or inside a subagent, two more fields appear: `agent_id` (subagent
identifier, present only inside a subagent call) and `agent_type` (agent name). Only `SessionStart`
hooks can receive a `model` field, and it is not always present. `PreModelSwitch` and
`PostModelSwitch` receive `from_model` and `to_model` instead of `model`.

### 2.2 — Per-Event Input Fields (Beyond Common Fields)

| Event | Event-specific input fields |
| --- | --- |
| `SessionStart` | `source` (`startup`, `resume`, `clear`, `compact`, or `fork`), optional `model`, `agent_type`, `session_title`; when `source` is `resume` or `fork` and the transcript has at least one Claude response (v2.1.251 or later): `seconds_since_last_response`, `context_tokens`, `prompt_cache_likely_expired`, `estimated_cache_write_usd` |
| `Setup` | `trigger` (`init` or `maintenance`) |
| `InstructionsLoaded` | `file_path`, `memory_type` (`User`, `Project`, `Local`, or `Managed`), `load_reason` (`session_start`, `nested_traversal`, `path_glob_match`, `include`, or `compact`), optional `globs`, `trigger_file_path`, `parent_file_path` |
| `UserPromptSubmit` | `prompt` (string) |
| `UserPromptExpansion` | `expansion_type` (`slash_command` or `mcp_prompt`), `command_name`, `command_args`, `command_source`, `prompt` |
| `MessageDisplay` | `turn_id`, `message_id`, `index`, `final` (bool), `delta` (streamed text chunk) |
| `PreToolUse` | `tool_name`, `tool_input` (schema depends on tool, see `§ 2.3`), `tool_use_id` |
| `PermissionRequest` | `tool_name`, `tool_input` (no `tool_use_id`), optional `permission_suggestions` array |
| `PermissionDenied` | `tool_name`, `tool_input`, `tool_use_id`, `reason` |
| `PostToolUse` | `tool_name`, `tool_input`, `tool_response` (the tool's structured `Output` object, for example `{filePath, type}` for `Write`), `tool_use_id`, optional `duration_ms` |
| `PostToolUseFailure` | `tool_name`, `tool_input`, `tool_use_id`, `error` (string), optional `is_interrupt` (bool), `duration_ms` |
| `PostToolBatch` | `tool_calls`: array of `{tool_name, tool_input, tool_use_id, tool_response}` — here `tool_response` is the **serialized `tool_result` content** the model sees, a different shape from `PostToolUse`'s structured output object |
| `Notification` | `message`, optional `title`, `notification_type` |
| `SubagentStart` | `agent_id`, `agent_type` |
| `SubagentStop` | `stop_hook_active`, `agent_id`, `agent_type`, `agent_transcript_path`, `last_assistant_message`, plus `background_tasks` and `session_crons` (scoped to the **parent** session) |
| `TaskCreated` | `task_id`, `task_subject`, optional `task_description`, `teammate_name`, `team_name` (deprecated) |
| `TaskCompleted` | Same shape as `TaskCreated`: `task_id`, `task_subject`, optional `task_description`, `teammate_name`, `team_name` |
| `Stop` | `stop_hook_active`, `last_assistant_message`, `background_tasks` (array; fields `id`, `type`, `status`, `description`, `command`, `agent_type`, `server`, `tool`, `name`), `session_crons` (array; fields `id`, `schedule`, `recurring`, `prompt`) |
| `StopFailure` | `error` (enum: `rate_limit`, `overloaded`, `authentication_failed`, `oauth_org_not_allowed`, `account_on_hold`, `billing_error`, `invalid_request`, `model_not_found`, `server_error`, `max_output_tokens`, `cloud_credential_error`, or `unknown`), optional `error_details`, optional `last_assistant_message` (here, the rendered API error string, not Claude's text) |
| `TeammateIdle` | `teammate_name`, `team_name` (deprecated) |
| `ConfigChange` | `source` (`user_settings`, `project_settings`, `local_settings`, `policy_settings`, or `skills`), optional `file_path` |
| `CwdChanged` | `old_cwd`, `new_cwd` |
| `DirectoryAdded` | `directory`, `source` (`slash_command` or `register_repo_root`) |
| `FileChanged` | `file_path`, `event` (`change`, `add`, or `unlink`) |
| `WorktreeCreate` | `name` (slug identifier) |
| `WorktreeRemove` | `worktree_path` (absolute path) |
| `PreCompact` | `trigger` (`manual` or `auto`), `custom_instructions` (string or `null`) |
| `PostCompact` | `trigger`, `compact_summary` |
| `PreModelSwitch` | `from_model`, `to_model`, `requested_model` (string or `null`), `source` (`command`, `picker`, or `sdk`), `context_tokens`, `prompt_cache_warm` (bool), `cache_ttl` (`5m` or `1h`), `estimated_cache_write_usd`, `pricing` (`configured`, `catalog`, or `default`) |
| `PostModelSwitch` | Same fields as `PreModelSwitch`, plus two extra `source` values: `auto` and `resume`. `requested_model` is `null` when `source` is `auto` |
| `Elicitation` | `mcp_server_name`, `message`, optional `mode` (`form` or `url`), `url`, `elicitation_id`, `requested_schema` |
| `ElicitationResult` | `mcp_server_name`, `action`, optional `mode`, `elicitation_id`, `content` |
| `SessionEnd` | `reason` (`clear`, `resume`, `logout`, `prompt_input_exit`, or `other`; `bypass_permissions_disabled` was removed in v2.1.234) |

### 2.3 — `tool_input` Schema by Tool (`PreToolUse` and `PostToolUse`)

| Tool | Fields |
| --- | --- |
| `Bash` | `command` (string), `description` (string, optional), `timeout` (number, ms), `run_in_background` (bool) |
| `PowerShell` | Same fields as `Bash` |
| `Write` | `file_path` (absolute), `content` |
| `Edit` | `file_path` (absolute), `old_string`, `new_string`, `replace_all` (bool) |
| `Read` | `file_path` (absolute), `offset` (number, optional), `limit` (number, optional) |
| `Glob` | `pattern`, `path` (optional) |
| `Grep` | `pattern`, `path` (optional), `glob` (optional), `output_mode` (`content`, `files_with_matches`, or `count`), `-i` (bool), `multiline` (bool) |
| `WebFetch` | `url`, `prompt` |
| `WebSearch` | `query`, `allowed_domains` (array, optional), `blocked_domains` (array, optional) |
| `Agent` | `prompt`, `description`, `subagent_type`, `model` (optional) |
| `AskUserQuestion` | `questions` (array of `{question, header, options, multiSelect}`), `answers` (object, optional — set only via `updatedInput`, never by Claude) |
| `ExitPlanMode` | `plan` (Markdown, injected from the plan file), `planFilePath` (injected), `allowedPrompts` (deprecated, ignored) |

For file tools (`Write`, `Edit`, `Read`), `tool_input.file_path` is **always absolute** and uses
the platform's native path separator — backslashes on Windows. A forward-slash comparison such as
`/src/` never matches a Windows backslash path; normalize separators before comparing.

For `PostToolUse` on the `Agent` tool, `tool_response` carries `status`
(`completed` or `async_launched`), `agentId`, `content`, `resolvedModel`, `modelsUsed`,
`totalTokens`, `totalDurationMs`, `totalToolUseCount`, and `usage`.

______________________________________________________________________

## § 3 — JSON Output Schema

### 3.1 — Universal Output Fields (Accepted by All Hooks; Some Events Discard or Reroute Them)

| Field | Default | Effect |
| --- | --- | --- |
| `continue` | `true` | If `false`, Claude stops processing entirely after the hook runs. This takes precedence over any event-specific decision field |
| `stopReason` | none | Message shown to the user when `continue` is `false`; stays in the conversation so Claude sees it if the conversation continues |
| `suppressOutput` | `false` | No effect — accepted but not acted on. A successful hook's stdout is never shown in the transcript regardless of this field's value; only the debug log records it |
| `systemMessage` | none | Warning shown to the user; in the Agent SDK or `--output-format stream-json`, may arrive as `SDKInformationalMessage` |
| `terminalSequence` | none | An allowlisted OSC escape sequence (`0`, `1`, `2`, `9`, `99`, `777`, or a bare BEL) that Claude Code emits on the hook's behalf. A non-allowlisted value is ignored |

Events that **explicitly discard** `continue` or `systemMessage` or both, per their own sections:
`ConfigChange` (both), `WorktreeCreate` and `WorktreeRemove` (both), `PreCompact` and `PostCompact`
(both), `MessageDisplay` (both — acts on `displayContent` instead), `Elicitation` and
`ElicitationResult` (both), `CwdChanged` and `FileChanged` (discard `continue`; show `systemMessage`
only as a brief terminal notice, not in the SDK message stream), `Notification` (discards both, but
still emits `terminalSequence`), `SessionEnd` (discards output fields including `systemMessage`),
`InstructionsLoaded` (discards all output), `StopFailure` (ignores output and exit code except
`terminalSequence`), `Setup` (discards all JSON output fields), `DirectoryAdded` (discards
`continue`; routes `systemMessage` to Claude as context for the `slash_command` source, or to the
debug log only for `register_repo_root`).

### 3.2 — Top-Level `decision` and `reason` Pattern

Used by `UserPromptSubmit`, `UserPromptExpansion`, `PostToolUse`, `PostToolUseFailure` (context
only, cannot block), `PostToolBatch`, `Stop`, `SubagentStop`, `ConfigChange`, and `PreCompact`. The
only valid value for `decision` is `block`. `Stop` and `SubagentStop` also accept
`hookSpecificOutput.additionalContext` for non-error feedback that keeps Claude going (`§3.3`).

### 3.3 — Per-Event Output and Decision Fields

| Event | Output fields beyond universal | Notes |
| --- | --- | --- |
| `SessionStart` | `hookSpecificOutput.additionalContext`, `initialUserMessage`, `sessionTitle`, `watchPaths`, `reloadSkills` | Plain stdout on exit 0 is *also* delivered to Claude directly, not only as JSON. `initialUserMessage` applies only in `-p` mode. `sessionTitle` is ignored on `clear` or `compact` sources. `reloadSkills: true` re-scans skill and command directories after hooks complete |
| `Setup` | None — all discarded | Cannot block on any exit code |
| `InstructionsLoaded` | None | No decision control at all |
| `UserPromptSubmit` | Top-level `decision` (`block`) and `reason`; `hookSpecificOutput.additionalContext`, `sessionTitle`, `suppressOriginalPrompt` | `decision: "block"` erases the prompt from context; `reason` is shown to the user only, never added to context |
| `UserPromptExpansion` | Top-level `decision` (`block`) and `reason`; `hookSpecificOutput.additionalContext` | Blocks the expansion |
| `MessageDisplay` | `hookSpecificOutput.displayContent` | Display-only; the transcript and Claude's own view keep the original text; no blocking |
| `PreToolUse` | `hookSpecificOutput.permissionDecision` (`allow`, `deny`, `ask`, or `defer`), `permissionDecisionReason`, `updatedInput`, `additionalContext` | `updatedInput` combines with `allow` (auto-approve) **or** `ask` (show modified input to the user); ignored for `defer`. Precedence when hooks disagree: `deny`, then `defer`, then `ask`, then `allow`. Deprecated top-level `decision` (`approve` or `block`) and `reason` still map to allow or deny |
| `PermissionRequest` | `hookSpecificOutput.decision` object: `behavior` (`allow` or `deny`), `updatedInput` (allow only), `updatedPermissions` (allow only), `message` (deny only), `interrupt` (deny only, bool) | No exit-2 fallback — omitting the `decision` object means nothing happens |
| `PermissionDenied` | `hookSpecificOutput.retry` (bool) | `retry: true` tells the model it may retry; ignored for no-verdict denials |
| `PostToolUse` | Top-level `decision` (`block`) and `reason`; `hookSpecificOutput.additionalContext`, `classifierContext` (v2.1.236 or later), `updatedToolOutput`, `updatedMCPToolOutput` | `decision: "block"` adds `reason` next to the unchanged tool result; `updatedToolOutput` replaces what Claude sees and must match the tool's output shape — a non-matching value is ignored for built-in tools, unvalidated for MCP tools |
| `PostToolUseFailure` | `hookSpecificOutput.additionalContext` | Context only — cannot block, the failure already happened |
| `PostToolBatch` | Top-level `decision` (`block`) or `continue: false`; `hookSpecificOutput.additionalContext` | Stops the agentic loop before the next model call; message comes from `reason` or `stopReason`, or stderr on exit 2 |
| `Notification` | None acted on except `terminalSequence` | Cannot block or modify notifications |
| `SubagentStart` | `hookSpecificOutput.additionalContext` | Cannot block creation; context is injected only once per subagent unless auto-compaction clears it |
| `SubagentStop` | Same as `Stop` (top-level `decision`/`reason`, `hookSpecificOutput.additionalContext`), `hookEventName: "SubagentStop"` | — |
| `TaskCreated` | Exit code 2 (stderr is the message) or top-level `{"decision":"block","reason":...}` | Either way Claude Code **deletes the task** and returns the message as a tool error. `continue: false` is ignored |
| `TaskCompleted` | Exit code 2 or `{"continue":false,"stopReason":...}` | `continue: false` stops the teammate entirely **only** if a teammate-turn-finish triggered the event; ignored if `TaskUpdate` triggered it (exit 2 still works there) |
| `Stop`, `SubagentStop` | Top-level `decision` (`block`, `reason` **required**); `hookSpecificOutput.additionalContext` | `decision: "block"` shows as a hook **error**; `additionalContext` shows as **"Stop hook feedback"** (non-error) — both keep the same loop protections (`stop_hook_active`, the 8-consecutive-block cap) |
| `StopFailure` | None — everything ignored except `terminalSequence` | — |
| `TeammateIdle` | Exit code 2 (stderr feedback, keeps working) or `{"continue":false,"stopReason":...}` (stops the teammate, `stopReason` shown to the user) | — |
| `ConfigChange` | Top-level `{"decision":"block","reason":...}` | `reason` is accepted but never shown to anyone; the `policy_settings` source can never be blocked |
| `CwdChanged` | `watchPaths` (array, replaces the dynamic `FileChanged` watch list), `systemMessage` (terminal notice only) | No blocking |
| `DirectoryAdded` | None — cannot block | `systemMessage` goes to Claude as context for `slash_command`, or debug-log-only for `register_repo_root` |
| `FileChanged` | `watchPaths`, `systemMessage` (terminal notice only) | Same semantics as `CwdChanged`; no blocking |
| `WorktreeCreate` | **Not JSON for command hooks** — the path is read from stdout's last non-empty line; HTTP hooks use `hookSpecificOutput.worktreePath` | Success or failure plus the returned path decide the outcome, not allow or block |
| `WorktreeRemove` | None — JSON discarded entirely | Exit code alone decides |
| `PreCompact` | Exit 2 or top-level `{"decision":"block"}` | Blocks compaction; stderr is shown to the user only, for manual `/compact` |
| `PostCompact` | None | No decision control |
| `PreModelSwitch` | `hookSpecificOutput.permissionDecision` (`allow`, `deny`, or `ask` — **no** `defer`), `permissionDecisionReason`; top-level `decision: "block"` also cancels | No `updatedInput` or `additionalContext` accepted. Precedence: `deny`, then `ask`, then `allow`. Only interactive `/model` shows a real `ask` prompt; elsewhere `ask` acts as a refusal |
| `PostModelSwitch` | `hookSpecificOutput.additionalContext`; plain stdout on exit 0 also delivered directly | Cannot block, the model already changed. If the hook is not done within 5 seconds of the next prompt, delivery happens on the *following* request instead |
| `Elicitation` | `hookSpecificOutput.action` (`accept`, `decline`, or `cancel`), `content` (accept only) | Exit 2 denies **silently** — no stderr shown anywhere |
| `ElicitationResult` | Same as `Elicitation` | Exit 2 turns the action into `decline`, silently |
| `SessionEnd` | None | No decision control |

______________________________________________________________________

## § 4 — Exit-Code Semantics and the Decision Tree

### 4.1 — General Rule

"The exit code doesn't act alone. Claude Code reads JSON output fields from stdout on every exit
code, not just 0 ... Exit 2's block is the one outcome JSON can't override."

### 4.2 — Exit Code 0

- The intended code for structured JSON control, or for silently succeeding. LAIATH limits exit-0 output to `§8` M4.
- For most events, stdout goes to the debug log only, never the transcript.
- **Exceptions that add plain-text stdout to Claude's context:** `UserPromptSubmit`,
  `UserPromptExpansion`, `SessionStart`, and `PostModelSwitch`.
- Stdout parsing rule, ignoring surrounding whitespace:
  - Starts with `{` and ends with `}` → parsed as JSON. If the output is multi-line and at least
    two lines each independently parse as JSON with none setting a recognized field, the whole
    output is treated as plain text instead. If one such line *does* set a field, the whole output
    is a **parse failure**.
  - Starts with `{` but does not end with `}` → plain text.
  - Starts with anything else, including a JSON array or a quoted JSON string → plain text.
- A schema-validation failure on exit 0 is a non-blocking error: the action proceeds, and the
  transcript shows a `<hook name> hook error` notice carrying the validation message.
- Unparseable JSON on exit 0 produces the same non-blocking error with a parse message. On the
  four plain-text-injecting events, Claude Code does **not** add the text in this case — before
  v2.1.248 it treated the text as plain text instead.
- Stderr on exit 0 goes to the debug log only; it never reaches the transcript, and Claude never
  sees it.

### 4.3 — Exit Code 2

- Blocks a blocking-capable event (`§4.5`) regardless of any JSON printed, even a JSON
  `permissionDecision: "allow"`.
- Claude Code still reads valid JSON on stdout, with one exception: `Elicitation` and
  `ElicitationResult` ignore `hookSpecificOutput` on exit 2.
- The blocking message is the `reason` from the JSON blocking decision if present and valid, else
  the stderr text.
- If the JSON fails schema validation on exit 2, the event **still blocks**, falls back to stderr
  for the message, and the validation failure is logged to the debug log only. This fallback
  requires v2.1.214 or later; earlier versions treated that combination as non-blocking.

### 4.4 — Other Exit Codes (1, 3, and so on)

Do not block on their own for most events. The outcome depends on stdout:

- Valid JSON that passes schema validation → the exit code is **ignored entirely**; the JSON alone
  decides the outcome, and the hook is not reported as an error.
- Valid JSON that fails schema validation → non-blocking error, same as the exit-0 case.
- Unparseable JSON → non-blocking error with a parse message.
- Plain text or empty stdout → non-blocking error: the transcript shows a `<hook name> hook error`
  notice plus the first line of stderr, prefixed `Failed with non-blocking status code:`.
- A hook that cannot start at all (bad path, not executable) lands in this same bucket — for
  example, a shell exit 127 with `Failed with non-blocking status code: /bin/sh: ... No such file
  or directory`.

> [!WARNING]
> "For most hook events, exit code 2 is the only exit code that blocks through the code alone.
> Without valid JSON on stdout, Claude Code treats exit code 1 as a non-blocking error ... even
> though 1 is the conventional Unix failure code." Exceptions: any non-zero exit from
> `WorktreeCreate` aborts creation; any non-zero exit from `WorktreeRemove` fails removal if the
> directory still exists afterward — regardless of JSON, in both cases.

### 4.5 — Exit Code 2 Behavior per Event

| Hook event | Can block? | What happens on exit 2 |
| --- | --- | --- |
| `PreToolUse` | Yes | Blocks the tool call |
| `PermissionRequest` | No | Not honored; flow proceeds unchanged. Deny via the `decision` object instead |
| `UserPromptSubmit` | Yes | Blocks prompt processing and erases the prompt |
| `UserPromptExpansion` | Yes | Blocks the expansion |
| `Stop` | Yes | Prevents stopping, continues the conversation |
| `SubagentStop` | Yes | Prevents the subagent from stopping |
| `TeammateIdle` | Yes | Prevents the teammate from going idle |
| `TaskCreated` | Yes | Rolls back task creation |
| `TaskCompleted` | Yes | Prevents the task from being marked completed |
| `ConfigChange` | Yes | Blocks the change, except for `policy_settings` |
| `StopFailure` | No | Output and exit code ignored except `terminalSequence` |
| `PostToolUse` | No | Shows stderr to Claude; the tool already ran |
| `PostToolUseFailure` | No | Shows stderr to Claude; the tool already failed |
| `PostToolBatch` | Yes | Stops the agentic loop before the next model call |
| `PermissionDenied` | No | Exit code and stderr ignored — denial already occurred. `retry: true` is the only lever |
| `Notification` | No | Exit code and stderr ignored |
| `SubagentStart` | No | Shows stderr to the user only, in the subagent's own transcript |
| `SessionStart` | No | Shows stderr to the user only |
| `Setup` | No | Exit code and stderr ignored |
| `SessionEnd` | No | Shows stderr to the user only |
| `CwdChanged` | No | Shows stderr to the user only |
| `DirectoryAdded` | No | Stderr goes to the debug log; the directory is already added |
| `FileChanged` | No | Shows stderr to the user only |
| `PreCompact` | Yes | Blocks compaction |
| `PostCompact` | No | Shows stderr to the user only |
| `PreModelSwitch` | Yes | Blocks the switch, shows stderr to the user |
| `PostModelSwitch` | No | Shows stderr to the user only; the model already switched |
| `Elicitation` | Yes | Denies the elicitation, silently — no stderr shown |
| `ElicitationResult` | Yes | Blocks the response, the action becomes `decline`, silently |
| `WorktreeCreate` | Yes | Any non-zero exit fails creation |
| `WorktreeRemove` | Yes | Any non-zero exit fails removal if the directory still exists |
| `InstructionsLoaded` | No | Exit code ignored |
| `MessageDisplay` | No | The original text is displayed |

For `SessionStart`, `SubagentStart`, and `PostModelSwitch`: exit-2 stderr renders in the transcript
as a `<hook name> hook error` notice, the same rendering as a non-blocking error — Claude does not
see it, and the session or subagent proceeds. `SubagentStart`'s notice appears in the *subagent's
own* transcript.

### 4.6 — HTTP Hook Status and Body Mapping

| Response | Outcome |
| --- | --- |
| 2xx, empty body | Success, equivalent to exit 0 with no output |
| 2xx, JSON object body | Parsed with the same JSON output schema as command hooks; a schema-validation failure produces a non-blocking error |
| 2xx, other body (for example, plain text) | Non-blocking error, same as non-2xx. The text is **not** added to Claude's context, even on the four plain-text-injecting events |
| Non-2xx | Non-blocking error, execution continues |
| Connection failure | Non-blocking error, execution continues |
| Timeout | Hook canceled, see `§4.7` |

HTTP hooks **cannot** signal blocking through status code alone — they must return a 2xx response
with the appropriate decision JSON. An event with its own failure contract (for example,
`WorktreeCreate`) applies that same contract to a failed HTTP hook.

### 4.7 — Timeouts

- Except for a hook run with `async: true`, Claude Code cancels `command`, `http`, and `mcp_tool`
  hooks at their `timeout`, **discarding output** — on most events this is equivalent to a silent
  exit 0 with no decision rendered.
- **`PreModelSwitch`**: a timed-out hook **blocks** the switch, the opposite of the general pattern.
- **`PreToolUse`**: a timed-out `command`, `http`, or `mcp_tool` hook does **not** block — the call
  proceeds through the normal permission flow. An Agent SDK callback hook that times out **does**
  block, returning a timeout error to Claude.
- Default timeouts: `command`, `http`, and `mcp_tool` hooks default to 600 seconds, lowered to 30
  seconds for `UserPromptSubmit`, `PreModelSwitch`, and `PostModelSwitch`, and 10 seconds for
  `MessageDisplay`. `prompt`-type hooks default to 30 seconds; `agent`-type hooks default to 60
  seconds. `SessionEnd` hooks of any type share a 1.5-second budget, raisable per-hook up to 60
  seconds, or via `CLAUDE_CODE_SESSIONEND_HOOKS_TIMEOUT_MS`.

### 4.8 — The Consolidated Decision Tree

Use this tree mechanically: locate the actual exit code, then the actual stdout shape, then read
off the resulting behavior. Every branch below is drawn directly from `§4.2`–`§4.7`.

```text
Hook process exits (or times out)
│
├─ TIMED OUT? (§4.7)
│   ├─ async: true hook → not enforced, no timeout applies
│   ├─ PreModelSwitch → BLOCKS the switch (opposite of the general rule)
│   ├─ PreToolUse, command, http, and mcp_tool hook → does NOT block; normal permission flow continues
│   ├─ PreToolUse, Agent SDK callback hook → BLOCKS; Claude receives a timeout error
│   └─ All other events → output discarded; behaves like a silent exit 0 (no decision)
│
├─ EXIT CODE == 2? (§4.3, §4.5)
│   ├─ Event does NOT support blocking (§4.5's "No" rows)
│   │   └─ Per-event fallback applies: PostToolUse and PostToolUseFailure still show stderr
│   │      TO CLAUDE (not a block); most others show stderr to the USER ONLY, or ignore it
│   │      entirely (PermissionDenied, Notification, Setup, InstructionsLoaded, MessageDisplay,
│   │      StopFailure — exit code and stderr both fully ignored)
│   │
│   └─ Event DOES support blocking (§4.5's "Yes" rows)
│       ├─ Valid JSON on stdout, passes schema, contains a blocking-reason field
│       │   → BLOCKS. Reason = the JSON's reason field (for example,
│       │     hookSpecificOutput.permissionDecisionReason, or a top-level reason)
│       ├─ Valid JSON on stdout, FAILS schema validation
│       │   → BLOCKS anyway (v2.1.214+). Reason = stderr. Validation failure logged to the
│       │     debug log only. Before v2.1.214: non-blocking error instead
│       ├─ No JSON, plain text, or empty stdout
│       │   → BLOCKS. Reason = stderr text, even if stderr is empty
│       └─ PER-EVENT EXCEPTIONS:
│           ├─ PermissionRequest: exit 2 WITHOUT a decision object → flow UNCHANGED, stderr
│           │   discarded, no fallback message at all
│           ├─ Elicitation / ElicitationResult: denies or declines, but stderr is shown
│           │   NOWHERE — fully silent
│           ├─ WorktreeCreate / WorktreeRemove: any non-zero exit fails the operation; the
│           │   JSON payload is irrelevant and discarded
│           └─ ConfigChange: policy_settings source can never be blocked even on exit 2
│               (hooks still fire and may log, but the block is ignored)
│
└─ EXIT CODE != 2 (0, 1, 3, ...) (§4.2, §4.4)
    ├─ stdout starts "{" and ends "}" → attempt JSON parse
    │   ├─ Multi-line, 2+ lines each independently valid JSON, none sets a recognized field
    │   │   → treated as PLAIN TEXT (not JSON)
    │   ├─ Multi-line, one such line DOES set a field → PARSE FAILURE
    │   ├─ Single JSON object, valid, PASSES schema
    │   │   → exit code IGNORED ENTIRELY; every field the event supports is honored
    │   │     (permissionDecision, additionalContext, updatedInput, systemMessage, and so on);
    │   │     the hook is NOT reported as an error
    │   └─ Single JSON object, valid, FAILS schema validation
    │       → NON-BLOCKING ERROR: action proceeds, transcript shows a
    │         "<hook name> hook error" notice with the validation message
    ├─ stdout starts "{" but does NOT end "}" → PLAIN TEXT
    ├─ stdout starts with anything else, including a JSON array or a quoted JSON string
    │   → PLAIN TEXT
    ├─ Unparseable-as-JSON stdout that looked JSON-shaped → NON-BLOCKING ERROR, notice carries
    │   the parse message. On the four plain-text-injecting events (UserPromptSubmit,
    │   UserPromptExpansion, SessionStart, PostModelSwitch), the text is NOT added to context
    │   (before v2.1.248 it was treated as plain text)
    └─ Plain text (by the rules above) or empty stdout
        ├─ Event is one of {UserPromptSubmit, UserPromptExpansion, SessionStart,
        │   PostModelSwitch} → text is injected into Claude's context AS-IS (no transcript
        │   entry; check the debug log to confirm delivery)
        └─ All other events → NON-BLOCKING ERROR: action proceeds, transcript shows
            "<hook name> hook error" plus the first line of stderr, prefixed
            "Failed with non-blocking status code:"

SPECIAL CASES OUTSIDE THIS TREE:
- WorktreeCreate / WorktreeRemove: outcome is exit-code-driven (any non-zero exit fails the
  operation) regardless of the above; WorktreeCreate additionally requires a valid path returned
  via stdout's last non-empty line (command hooks) or hookSpecificOutput.worktreePath (HTTP hooks)
- StopFailure: output and exit code ignored on every branch except terminalSequence
- continue: false in valid, schema-passing JSON overrides ANY event-specific decision on that
  same JSON object, on every event that does not explicitly discard continue (§3.1)
```

______________________________________________________________________

## § 5 — Output Routing

Governing statements:

- **Debug log**: written for essentially everything a hook produces; visible only via
  `claude --debug`, `--debug-file <path>`, or `/debug`. Not visible in a normal session.
- **Transcript** (`Ctrl+O`): shows blocking feedback, `<hook name> hook error` notices, and
  `systemMessage` when the event does not reroute or discard it. A *successful* hook's raw stdout
  is **never** shown in the transcript.
- **Model context**: reached only through a recognized field being read into the conversation —
  `additionalContext`, a blocking `reason`, plain-text stdout on the four special events, or
  `stopReason` when `continue: false` — never as a side effect of exit code or stdout shape alone.
- **User or terminal only**: `systemMessage` on events that reroute it to "user only" (for example,
  `SessionStart`, `SubagentStart`, or `PostModelSwitch` exit-2 stderr), or `terminalSequence`.

### 5.1 — Routing by Scenario

| Scenario | Debug log | Transcript | Model context |
| --- | --- | --- | --- |
| Exit 0, empty or non-JSON stdout, most events | Recorded | Not shown | Not shown |
| Exit 0, plain-text stdout, on `UserPromptSubmit`, `UserPromptExpansion`, `SessionStart`, or `PostModelSwitch` | Recorded | Not shown as a chat message | **Injected** as a system reminder Claude reads on its next turn |
| Exit 2, blocking-capable event, stderr present, no valid JSON reason | Recorded | Shown — feedback varies, some events show it to the user and some to Claude, per `§4.5` | Reason delivered to Claude for events where blocking feeds Claude (for example, `PreToolUse` deny, `Stop` block) |
| Exit 2, blocking-capable event, valid JSON blocking reason present | Recorded, raw JSON too | Reason from JSON, shown per the event's rendering rules | Delivered per event, for example `permissionDecisionReason` to Claude for a `deny` |
| Exit 2, event with no exit-2 fallback (`PermissionRequest` without a `decision` object) | Recorded | Nothing | Nothing — flow unchanged |
| Exit 2, `Elicitation` or `ElicitationResult` | Recorded | **Nowhere** | **Nowhere** — fully silent denial |
| Valid JSON passes schema, `additionalContext` set | Recorded, raw | Not shown as a chat message | **Injected** as a system reminder at the event-specific location |
| Valid JSON passes schema, `systemMessage` set | Recorded | Shown as a user notice unless the event reroutes it (terminal-only for `CwdChanged` and `FileChanged`; to-Claude-as-context for `DirectoryAdded` via `slash_command`; discarded for `ConfigChange`, `WorktreeCreate` and `WorktreeRemove`, `PreCompact` and `PostCompact`, `MessageDisplay`, `Elicitation` and `ElicitationResult`, `SessionEnd`, `Setup`, `InstructionsLoaded`, `StopFailure`, `Notification`) | Not injected into model context, except the `DirectoryAdded` and `slash_command` case |
| `Stop` or `SubagentStop`, `decision: "block"` | Recorded | Shown, labeled a **hook error** | Delivered — `reason` becomes Claude's next instruction |
| `Stop` or `SubagentStop`, `hookSpecificOutput.additionalContext` | Recorded | Shown, labeled **"Stop hook feedback"**, not an error | Delivered — same loop protections as `decision: "block"` |
| Valid JSON fails schema validation, non-2 exit | Recorded, plus validation message | `<hook name> hook error` notice with the validation message | Not delivered |
| Valid JSON fails schema validation, exit 2, blocking-capable | Recorded, validation failure logged | Per the event's blocking-message routing, using **stderr** as fallback | Delivered via the stderr fallback where applicable |
| Unparseable JSON, non-2 exit | Recorded, plus parse message | `<hook name> hook error` notice with the parse message | Not delivered |
| Unparseable JSON, exit 2, blocking-capable | Recorded | Per the event's routing | Stderr is the reason, delivered where the event feeds Claude |
| Stderr, exit 0 | Recorded | Never shown | Never seen by Claude |
| `WorktreeCreate` or `WorktreeRemove` | Recorded | Shown on failure | No context path — path and exit code only |
| `StopFailure` | Recorded | Not shown (output and exit code ignored) | Not delivered, except `terminalSequence` still fires |
| `PermissionDenied`, `retry: true` | Recorded | Not a context string — changes retry eligibility directly | Model told via a Claude-Code-generated message that it may retry |
| `MessageDisplay`, `displayContent` set | Recorded | **Live render only** — not persisted to the transcript | Claude always sees the **original** delta, never the replacement |
| HTTP hook, 2xx plain-text body | Recorded server-side and in the debug log | Non-blocking error notice | Never added to context, even on the four special events |

### 5.2 — Documented Gotchas (source: hooks-guide.md "Limitations and troubleshooting", cross-checked against hooks.md)

1. **Hook not firing.** Check `/hooks` shows it under the correct event; the matcher is
   case-sensitive and must match the tool name exactly; confirm the right event type is used
   (`PreToolUse` versus `PostToolUse`; `PermissionRequest` only fires when Claude Code is about to
   prompt).
2. **Hook error in output.** The script exited non-zero unexpectedly — test manually by piping
   sample JSON and checking `$?`. "command not found" means use absolute paths or
   `${CLAUDE_PROJECT_DIR}`, or switch to exec form (`"args": []`) to avoid shell quoting. "jq:
   command not found" means install `jq` or use Python or Node instead. A JSON *validation*
   message means stdout parsed as JSON but failed schema; a JSON *parse* message means stdout
   looked like JSON but was not valid — both can happen even on exit 0. Build payloads with a JSON
   encoder rather than string concatenation to avoid parse failures.
3. **`/hooks` shows no hooks configured.** The file watcher may have missed the change — restart
   the session; verify the JSON is valid (no trailing commas or comments); confirm the file
   location (`.claude/settings.json` versus `~/.claude/settings.json`).
4. **Stop hook hits the block cap.** Claude Code overrides a `Stop` hook after it blocks 8 times in
   a row without progress, ending the turn with a warning. The hook must check `stop_hook_active`
   and exit early if `true`. Raise the cap via `CLAUDE_CODE_STOP_HOOK_BLOCK_CAP` if legitimately
   needed.
5. **Hook JSON has no effect**, for two distinct causes:
   - Extra output before the JSON — usually an unconditional `echo` in a shell profile sourced by
     the hook's non-interactive shell — makes stdout no longer start with `{`, so it is treated as
     plain text and the JSON is silently ignored. On exit 0, nothing appears in the transcript;
     only the debug log records the parse attempt. Fix by gating profile echoes on
     `[[ $- == *i* ]]`.
   - A field placed at the wrong JSON level, for example `permissionDecision` at the top level
     instead of inside `hookSpecificOutput` — the JSON still parses, and the field is silently
     dropped with no error. Detect via `claude --debug`, searching for `Hook JSON output had
     unrecognized keys`.
6. **`PostToolUse` cannot undo actions.** The tool has already executed by the time the hook runs.
7. **`PermissionRequest` non-interactive caveats.** In `-p` mode, the prompt this hook fires for
   only exists if an Agent SDK `canUseTool` callback supplies it; otherwise use `PreToolUse` for
   automated decisions. Background subagents cannot show a prompt in non-interactive mode — if no
   hook returns a decision, the call is **denied by default**.
8. **`Stop` hooks do not fire on user interrupts**; API errors fire `StopFailure` instead.
9. **Concurrent `updatedInput` writers.** When multiple `PreToolUse` hooks return `updatedInput`,
   the **last one to finish** wins, and hook execution order is non-deterministic since hooks run
   in parallel. Avoid having more than one hook modify the same tool's input.
10. **`PreToolUse` hooks fire before permission-mode checks in every mode**, including
    `bypassPermissions` — a hook `deny` cannot be bypassed by permission mode. The reverse is not
    symmetric: a hook `allow` does not override deny rules or bypass
    `requiresUserInteraction` or org-`ask` prompts.
11. **Combining hooks does not stop side effects.** One hook returning `deny` does not stop sibling
    hooks from executing — a logging hook's write still happens even though a sibling hook denies
    the same tool call. Do not rely on one hook's deny to suppress side effects in another hook.
12. **`@`-referenced files bypass `PreToolUse` entirely.** Files referenced with `@` in a prompt are
    inserted directly while building the prompt, with no tool call — no `PreToolUse` fires,
    including for matchers on `Read`. Use a `Read` deny rule in permissions instead to block
    specific paths.
13. **File path case-sensitivity and backslash gotcha on Windows.** File-tool paths are always
    absolute with the platform's native separator; a forward-slash check (`/src/`) never matches a
    Windows backslash path, silently letting the tool call proceed unblocked. Normalize separators
    first.
14. **`FileChanged` matcher is not a regex for building its watch list**, even though it can look
    like a candidate for one: values are `|`-split into **literal filenames** — `^\.env` would
    watch a file literally named `^\.env`.
15. **A `WorktreeCreate` command hook cannot emit JSON for its path.** Claude Code reads the
    worktree path from stdout's *last non-empty line*; only HTTP hooks can use
    `hookSpecificOutput.worktreePath`. Absolute paths containing `.` or `..` segments, or passing
    through a repo-internal symlink, are refused as of v2.1.216.
16. **`FileChanged` and `CwdChanged` infinite-loop risk.** A normalization hook that always
    rewrites the file, even producing no net change, re-triggers itself on every save; guard with a
    check (for example `grep`) before calling an in-place editor.
17. **Security disclaimer.** "Command hooks execute shell commands with your full user
    permissions. They can modify, delete, or access any files your user account can access. Review
    and test all hook commands before adding them to your configuration."
18. **Security best practices.** Validate and sanitize inputs, always quote shell variables
    (`$VAR`, not `$VAR`), block path traversal by checking for `..`, use absolute paths, and skip
    sensitive files (`.env`, `.git/`, keys).
19. **Workspace trust.** In an interactive session, hooks from every settings file — including your
    own `~/.claude/settings.json` — are held back until the workspace-trust dialog is accepted for
    that folder. In `-p` or SDK sessions, the dialog is never shown and the folder is treated as
    trusted, so hooks committed in a cloned repo's `.claude/settings.json` run in a folder never
    manually trusted. Mitigations: review `.claude/` settings first, use `--bare`, or
    `--settings '{"disableAllHooks": true}'`.

______________________________________________________________________

## § 6 — `settings.json` Registration Schema

### 6.1 — Nesting Structure

```text
hooks (object)
 └─ <EventName> (array of "matcher groups")
     └─ { "matcher": "<pattern>", "hooks": [ <handler>, <handler>, ... ] }
```

Three levels: the hook event, the matcher group or filter, and one or more hook handlers. The
schema as documented is always an **array** of matcher-group objects at the event level, and an
**array** of handler objects inside each group — there is no documented single-object, non-array
alternate form at either level, even for a single hook.

### 6.2 — Matcher Syntax

See `§1.1` above for the full matcher evaluation rules, per-event applicability, and `FileChanged`
and `StopFailure`'s narrower exact-match character set.

### 6.3 — Hook Handler Fields

**Common to all five handler types** (`command`, `http`, `mcp_tool`, `prompt`, `agent`):

| Field | Required | Description |
| --- | --- | --- |
| `type` | Yes | One of `command`, `http`, `mcp_tool`, `prompt`, or `agent` |
| `if` | No | Permission-rule-syntax filter (for example `Bash(git *)`, `Edit(*.ts)`). Only evaluated on tool events: `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `PermissionRequest`, `PermissionDenied`. On any other event, a hook with `if` set **never runs**. Exactly one rule — no `&&`, `||`, or list syntax; use separate handlers for multiple conditions |
| `timeout` | No | Seconds before cancellation, see `§4.7` for defaults. Not enforced on `async: true` command hooks |
| `statusMessage` | No | Custom spinner text while the hook runs |
| `once` | No | If `true`, removes the hook after its first *successful* run. A failed, blocked (exit 2), or timed-out run leaves it in place. **Only honored in skill frontmatter** — ignored in settings files and agent frontmatter |

**Command-hook-specific fields:**

| Field | Required | Description |
| --- | --- | --- |
| `command` | Yes | Executable or shell string. With `args` set, this is the executable name or path only (exec form) |
| `args` | No | Argument vector — spawns `command` directly with no shell (exec form) |
| `async` | No | If `true`, runs in the background without blocking Claude's turn |
| `asyncRewake` | No | If `true`, runs in the background and wakes Claude on exit code 2; stderr, or stdout if stderr is empty, is shown to Claude as a system reminder |
| `shell` | No | `bash` or `powershell`. Defaults to `bash`, or `powershell` on Windows without Git Bash. Ignored when `args` is set |

**HTTP-hook-specific fields:** `url` (required), `headers` (optional, supports `$VAR` and `${VAR}`
interpolation), `allowedEnvVars` (list of environment variable names allowed to interpolate;
unlisted references resolve to an empty string).

**MCP-tool-hook-specific fields:** `server` (required — a configured MCP server name, or
`plugin:<plugin-name>:<server-name>` for a plugin-bundled server), `tool` (required), `input`
(optional, supports `${path}` substitution from the hook's JSON input, for example
`${tool_input.file_path}`).

**Prompt-hook and agent-hook fields:** `prompt` (required, `$ARGUMENTS` placeholder for the hook's
input JSON), `model` (optional, defaults to a fast model).

### 6.4 — Exec Form vs. Shell Form

- **Exec form**, when `args` is present: `command` is resolved as an executable on `PATH` and
  spawned directly with `args` as argv, with no shell involved. There is no tokenization; special
  characters pass through verbatim. Placeholders substitute as plain strings into `command` and
  each `args` element.
- **Shell form**, when `args` is absent: the `command` string is passed to a shell (`sh -c` on
  macOS or Linux, Git Bash on Windows, PowerShell if Git Bash is absent, or the `shell` field's
  explicit choice). The shell tokenizes, expands variables, and interprets pipes, `&&`, redirects,
  and globs.
- On Windows, exec form requires a real executable (`.exe`); `.cmd` or `.bat` npm shims cannot be
  spawned without a shell — invoke via `node` directly instead, or use shell form.

### 6.5 — Path Placeholders

- `${CLAUDE_PROJECT_DIR}`: the project root where the session started. Stays fixed even inside a
  worktree — use `cwd` from the hook's input to track the worktree path instead.
- `${CLAUDE_PLUGIN_ROOT}`: the plugin's install directory.
- `${CLAUDE_PLUGIN_DATA}`: the plugin's persistent data directory.
- All three are also exported as environment variables (`CLAUDE_PROJECT_DIR`,
  `CLAUDE_PLUGIN_ROOT`, `CLAUDE_PLUGIN_DATA`) on the spawned process.
- Plugin hooks additionally substitute `${user_config.*}`, exec form only — shell-form plugin
  hooks referencing `${user_config.*}` fail with an error (before v2.1.207, shell form also
  substituted it).

### 6.6 — Hook Locations, Scope, and Merge Behavior

| Location | Scope | Shareable |
| --- | --- | --- |
| `~/.claude/settings.json` | All projects | No, local to the machine |
| `.claude/settings.json` | Single project | Yes, committable |
| `.claude/settings.local.json` | Single project | No, gitignored |
| Managed policy settings | Organization-wide | Yes, admin-controlled |
| Plugin `hooks/hooks.json` | While the plugin is enabled | Yes, bundled |
| Skill frontmatter | Rest of the session once invoked | Yes, in the skill file |
| Subagent frontmatter | While that subagent runs | Yes, in the subagent file |

**Merge, not replace.** Hooks from settings files, managed policy settings, and plugins also run
inside subagents. Hook entries merge across settings levels rather than replacing each other: user,
project, and local settings add their own hooks without removing managed ones. If the *same*
handler is defined in more than one settings file, it runs **once**; a plugin's or skill's copy of
the same handler stays separate.

**`disableAllHooks`**: set `true` in a settings file to disable all hooks from that level and
below in precedence. Precedence follows normal settings precedence, so project can override user.
`disableAllHooks` set outside managed settings **cannot** disable managed hooks — only a
managed-level `disableAllHooks` can. `--settings '{"disableAllHooks": true}'` takes precedence over
project or local settings for a single run. There is no way to disable one hook individually while
keeping it configured.

**Enterprise `allowManagedHooksOnly`**: blocks user, project, local, and plugin hooks, except
plugins force-enabled via managed `enabledPlugins`. Also narrows `statusLine`, `fileSuggestion`,
and `subagentStatusLine` to managed settings only; disables `command`-source plugins (v2.1.229 or
later) and marketplace `headersHelper` commands unless `disableCommandPluginSources` is explicitly
`false`.

### 6.7 — The `if` Field and Bash Matching

`if` uses permission-rule syntax (for example `Bash(git *)`, `Edit(*.ts)`) to filter by tool
name **and** arguments together — narrower than `matcher`, which filters by tool name only at the
group level. Leading `VAR=value` assignments are stripped before matching. This is best-effort:
"When Claude Code can't determine which commands the Bash input runs, it runs your hook regardless
of the pattern." Use the permission system, not a hook, for a hard allow or deny.

| `if` pattern | Bash command | Runs? | Why |
| --- | --- | --- | --- |
| `Bash(git *)` | `FOO=bar git push` | Yes | Leading assignment stripped |
| `Bash(git *)` | `npm test && git push` | Yes | Each subcommand checked |
| `Bash(rm *)` | `echo $(rm -rf /)` | Yes | `$()` and backtick contents checked |
| `Bash(rm *)` | `echo $(date)` | No | No subcommand matches |
| `Bash(cat *)` | `echo before $(date) after` | No | Neither the full command nor `date` matches |
| `Bash(git *)` | `$TOOL git push` | Yes | `$TOOL` cannot be resolved, runs anyway |
| `Bash(git push *)` | `echo $(date)` | Yes | Patterns specifying more than the command name run anyway on `$()`, backtick, or `$VAR` content |

______________________________________________________________________

## § 7 — Documented Ambiguities and Version-Gated Behaviors

This standard does not silently resolve an ambiguity in its own source material. Each item below
states the ambiguity as found, and the safe conservative rule this standard adopts.

### 7.1 — Confirmed conflict: `updatedInput` pairing on `PreToolUse`

A secondary knowledge document claimed `updatedInput` only takes effect paired with
`permissionDecision: "allow"`. The official reference (`§3.3`, `PreToolUse` row) states it
combines with **either** `allow` (auto-approve) **or** `ask` (show the modified input to the
user), and is ignored only when paired with `defer`. **Resolution: the official reference wins.**
`updatedInput` is valid with `allow` or `ask`; do not assume it silently does nothing when
paired with `ask`.

### 7.2 — Internal-consistency caution: `SubagentStart`'s decision mechanism

A secondary source's per-event table labels `SubagentStart`'s decision mechanism "None," which
could be misread as "no output capability at all." The official reference confirms
`SubagentStart` hooks **can** return `hookSpecificOutput.additionalContext` — they only cannot
block subagent creation. **Conservative rule: "None" here means "no blocking decision," not "no
output."** Consult `§3.3`'s `SubagentStart` row, not a bare "None" label, for what the event
actually supports.

### 7.3 — Unresolved internal inconsistency: total event count

Earlier sources of this event list disagreed on the total (38, 33 rows, 32). **Conservative rule: treat the 33-event glossary in `§1` as the working set**, and verify
against a fresh read of `hooks.md` or the live `/hooks` command before concluding an event outside
this list does not exist.

### 7.4 — Version-gated behaviors: treat the older, more conservative behavior as possibly active

Several rules in this file are stated as version-gated (for example: the
exit-2-schema-failure-still-blocks fallback requires v2.1.214 or later; the four-plain-text-events'
non-injection-on-parse-failure requires v2.1.248 or later; `prompt_id` requires v2.1.196 or later;
`scratchpad_dir` requires v2.1.257 or later; `classifierContext` requires v2.1.236 or later;
shell-form `${user_config.*}` substitution changed at v2.1.207; command-source plugin restrictions
apply from v2.1.229; `WorktreeCreate` path-refusal rules apply from v2.1.216; the async-hook
malformed-JSON crash-on-resume bug was fixed at v2.1.202). **Conservative rule: when the running
Claude Code version is unknown, do not rely on the newer, safer behavior being active** — write and
audit hook scripts assuming the older behavior is possible, and confirm the actual running version
before depending on a version-gated fix or feature.

______________________________________________________________________

## § 8 — Hook Message Contract (LAIATH)

This section is the single owner of M1-M7 and the 200 B `systemMessage` limit; every other file cites them by id (`SID-009 M<n>`).

- **M1 shape.** Agent-read text (`reason`, `permissionDecisionReason`, violation `additionalContext`) is line 1 `<hook>: denied|blocked (<reason-id>) - <what was detected, naming the offending value>`, line 2 `NEXT: <one imperative correction doable with a tool the receiver holds>`; optional `STOP:` (the retry would loop), `RULE: RC<n>`, one `DETAIL:`. At most 3 steps; text for a subagent never says "ask the user".
- **M2 length.** A line is at most 400 B; the first text per reason id at most 1300 B; a repeat of the same (reason id, lineage) is the delta only, at most 850 B. The 8,500-char cap (SID-010 `C-CI01`) is a platform guard only.
- **M3 audience.** Model fields carry M1 text. `systemMessage` is user-facing: only on a deny or block, one plain sentence, at most 200 B, no `NEXT:`. Debug, trace, timing, internal-fault and "hook ran" text goes to the fault log (`_hook_errors.py`), never stdout or stderr; only a closed-mode `HOOK-ERROR` deny prints (M1 shape).
- **M4 silent pass.** With nothing to deny or report, the hook exits 0 with empty stdout and stderr on every path, skips included: no `systemMessage`-only JSON, no decision key. Exit-0 output is only one of three declared classes: (1) registered context injectors (`SessionStart`, `SubagentStart`, `UserPromptSubmit`) within the SID-010 `§2` caps; (2) a model-facing act-notice with M1 `NEXT:`, once per condition key; (3) a once-per-session state notice that changes what the agent may do. Every printing hook is in the test allowlist with class and reason.
- **M5 no duplication.** The same sentence is not placed in two fields of one output.
- **M6 one owner per rule sentence.** A rule has one `RC<n>` id and one canonical sentence; hook text (`RULE: RC<n>`), `_option_pipeline_conduct.json`, `CLAUDE.md`, `AGENTS.md` and the owning agent `.md` carry it verbatim or by id, all changed in one commit. **M6b:** a block puts the correction in `reason`, a `PostToolUse` warning in `additionalContext`; neither relies on `systemMessage`.
- **M7 triage.** A test that fails after a hook change is HOOK-WRONG (the output violates M1-M6, the rule card or the spec: fix the hook, keep the test), TEST-WRONG (the test pins wording no standard requires: change the test) or BOTH/undecidable (record with `decide.py` and cite the id). The edit leaves a provenance comment (template: `.claude/hooks/tests/WRITING_TESTS.md`, HOOK-CHANGE-TRIAGE).

______________________________________________________________________

## §C — Compliance Checklist

Every check below is tagged **Hard** (violating it breaks the actual Claude Code hook contract —
wrong exit code, malformed JSON, a misplaced field, or silently dropped output) or **Soft** (a
best-practice reminder that improves quality but does not break the contract if omitted).

### JSON output structure

| Check-ID | Enforcement | Check | Correct state |
| --- | --- | --- | --- |
| C-HK01 | Hard | Capture the hook's actual stdout and confirm it contains only the JSON payload, no leading or trailing text | Stdout starts with `{` and ends with `}` with nothing else present, per `§4.2`'s parsing rule |
| C-HK02 | Hard | For every event-specific field emitted (`permissionDecision`, `additionalContext`, `updatedInput`, `retry`, `displayContent`, `decision` object fields), confirm it is nested under `hookSpecificOutput` where `§3.3` requires it | No event-specific field sits at the top level where `hookSpecificOutput` nesting is required |
| C-HK03 | Hard | Confirm the JSON emitted matches the exact field names in `§3.1` and `§3.3` for the firing event, not a similarly-named or guessed field | Field names match this file's tables character-for-character |
| C-HK04 | Soft | Confirm a deny or block sets a `systemMessage` the user can read without the debug log (`§8` M3) | One plain sentence, at most 200 B, on a deny or block only; none on a pass |

### Exit-code usage

| Check-ID | Enforcement | Check | Correct state |
| --- | --- | --- | --- |
| C-HK05 | Hard | For a hook intended to block a blocking-capable event, confirm it exits 2, not 1 or any other non-zero code | Exit code is exactly 2 on the blocking path, per `§4.3` and `§4.5` |
| C-HK06 | Hard | For an event with no blocking support (`§4.5`'s "No" rows), confirm the script does not assume exit 2 blocks it | Script's design matches the per-event fallback in `§4.5`'s third column, not an assumed block |
| C-HK07 | Hard | Confirm the script does not rely on a non-2, non-zero exit code (1, 3, and so on) to block anything | Per `§4.4`, such codes never block on their own; only schema-passing JSON on the same stdout decides the outcome |
| C-HK08 | Hard | Test the script's actual exit-code and stdout combination against `§4.8`'s decision tree for every reachable branch | Tree correctly predicts the observed behavior for every branch |

### Event and schema selection

| Check-ID | Enforcement | Check | Correct state |
| --- | --- | --- | --- |
| C-HK09 | Hard | Confirm the hook is registered under an event that actually supports the intended decision mechanism (`§3.3`) | Event's `§3.3` row includes the field the script emits |
| C-HK10 | Hard | For `PreToolUse` and `PostToolUse` scripts reading `tool_input`, confirm field names match `§2.3`'s per-tool schema for the tool actually matched | Fields read match the schema exactly, including absolute-path and platform-separator handling |
| C-HK11 | Soft | Confirm a `matcher` is not applied to an event with no matcher support (`§1` glossary) under the mistaken belief it filters anything | Matcher omitted, or the author is aware it is silently ignored |

### `settings.json` registration

| Check-ID | Enforcement | Check | Correct state |
| --- | --- | --- | --- |
| C-HK12 | Hard | Confirm the hooks block is nested `hooks.<Event>[].hooks[]` per `§6.1`, using arrays at both levels | Matches the three-level array structure exactly |
| C-HK13 | Hard | If `if` is set on a handler, confirm the event is one of the five tool events that evaluate it (`§6.3`) | `if` is present only on `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `PermissionRequest`, or `PermissionDenied` handlers |
| C-HK14 | Soft | Confirm shell variables inside a `command`-type handler's shell-form script are quoted (`$VAR`) | No unquoted variable expansion in the registered command |
| C-HK15 | Soft | Confirm the `command` field uses `${CLAUDE_PROJECT_DIR}` or an absolute path rather than a bare relative command name | No reliance on ambient `PATH` resolution for the hook's own script |

### Message contract

| Check-ID | Enforcement | Check | Correct state |
| --- | --- | --- | --- |
| C-HK16 | Hard | Agent text has a verdict line, `NEXT:` and the M2 budgets (`§8` M1, M2) | M1 shape within 400/1300/850 B |
| C-HK17 | Hard | Skip and pass paths print nothing; exit-0 output is allowlisted (`§8` M4) | Silent pass; allowlist has class and reason |
| C-HK18 | Hard | `systemMessage` only on a deny or block, at most 200 B, no `NEXT:`, no duplicate field (`§8` M3, M5) | One plain user sentence |
| C-HK19 | Hard | No debug or trace text outside the fault log (`§8` M3) | Faults go to `_hook_errors.py` |
| C-HK20 | Hard | A rule sentence is equal across hook text, conduct json, `CLAUDE.md`, `AGENTS.md` and cites its `RC<n>` (`§8` M6) | Verbatim or by id |
| C-HK21 | Soft | Every copy of a changed text is updated in the same commit (`§8` M6) | No stale copy |
| C-HK22 | Hard | A test edit caused by a hook change carries the HOOK-CHANGE-TRIAGE comment (`§8` M7) | Comment within 10 lines |
| C-HK23 | Soft | One verdict shape across hooks (three coexist today) | Converge on M1 |

______________________________________________________________________

## §P — Prohibited Patterns

| Pattern | Enforcement | Failure symptom | Correct alternative |
| --- | --- | --- | --- |
| Shell-profile output (an unconditional `echo` in a sourced profile) prepends text before the hook's JSON | Hard | Combined stdout no longer starts with `{`; Claude Code treats *all* of stdout as plain text and silently discards the JSON — nothing appears in the transcript, only the debug log records the parse attempt | Gate profile echoes on `[[ $- == *i* ]]` so a non-interactive hook invocation prints nothing extra |
| An event-specific field (`permissionDecision`, `additionalContext`, and so on) placed at the top level instead of inside `hookSpecificOutput` | Hard | JSON still parses and passes schema, but Claude Code silently drops the misplaced field with no error anywhere in the transcript | Nest every event-specific field under `hookSpecificOutput`, per `§3.3` |
| A hook script assumes exit code 1 blocks a blocking-capable event | Hard | The tool call, prompt, or stop proceeds unblocked; the transcript shows only a non-blocking `Failed with non-blocking status code:` notice, not the intended block | Exit code 2 for the blocking path, per `§4.3` and `§4.5` |
| `updatedInput` emitted assuming it only works paired with `allow` | Hard | A script built around that false belief never exercises the `ask` path, or treats a legitimate `ask`-plus-`updatedInput` combination as unsupported | `updatedInput` is honored with `allow` or `ask`; only `defer` ignores it (`§7.1`) |
| A `WorktreeCreate` command hook emits its result path as `hookSpecificOutput.worktreePath` | Hard | Command hooks never read JSON for this purpose; Claude Code reads the path only from stdout's last non-empty line, so the intended path is silently never delivered | Print the path as the last non-empty stdout line for command hooks; reserve `hookSpecificOutput.worktreePath` for HTTP hooks only |
| A `FileChanged` matcher is written as a regular expression (for example, `^\.env`) expecting pattern matching | Hard | Values are `\|`-split into literal filenames; the watcher silently watches a file literally named `^\.env`, not `.env` files matching a pattern | Use only literal filenames, `\|`-separated, for `FileChanged` matchers |
| A file-tool path check compares only forward-slash patterns (for example, `path.includes("/src/")`) | Hard | On Windows, `tool_input.file_path` uses backslashes; the forward-slash check never matches, silently letting the tool call proceed unblocked | Normalize path separators before comparing, on every platform |
| A hook registers `if` on a non-tool event (for example, `SessionStart`) | Hard | `if` is only evaluated on the five tool events; on any other event the hook with `if` set **never runs at all**, with no error | Remove `if` from non-tool-event handlers; use `matcher` instead where the event supports it |
| A `Stop` hook never checks `stop_hook_active` before blocking again | Hard | After 8 consecutive blocks without progress, Claude Code force-ends the turn with a warning, overriding the hook's intended control flow | Check `stop_hook_active` in the input and exit early (exit 0, no block) if `true` |
| Multiple `PreToolUse` hooks on the same matcher each return `updatedInput` | Hard | Execution order is non-deterministic since hooks run in parallel; the last one to finish silently wins, producing unpredictable input mutation | Have exactly one hook modify a given tool's input; use `additionalContext` from the others instead |
| A hook script emits `decision`, `permissionDecision`, or `continue` while running with `async: true` | Hard | These control fields have no effect on an async hook — the action they would control has already completed by the time the process exits; a malformed field is silently dropped (pre-v2.1.202, could crash the session on resume) | Do not rely on decision fields from an async hook; use `asyncRewake` if the hook needs to reach Claude on exit 2 |
| A logging hook assumes a sibling `PreToolUse` hook's `deny` will suppress its own side effect | Soft | The logging hook's write (or any other side effect) still happens even though a sibling hook denies the same tool call — hooks run in parallel and each completes independently | Do not rely on one hook's deny to suppress another hook's side effects; gate each hook's own side effect independently if that matters |
| A hook script relies on a bare command name and ambient `PATH` resolution | Soft | "command not found" surfaces as a visible non-blocking-error notice (`Failed with non-blocking status code: ... No such file or directory`), rather than the hook running as intended | Use `${CLAUDE_PROJECT_DIR}` or an absolute path, or exec form with `args`, per `§6.5` |
| A shell-form hook script leaves variable expansions unquoted (`$VAR` instead of `$VAR`) | Soft | Word-splitting or glob expansion can corrupt the value passed to the script's logic; a general script-security hygiene defect, not itself a JSON or exit-code contract violation | Always quote shell variables in a hook's own shell-form command |
| No `systemMessage` set on a hook that denies or blocks | Soft | The user has no visible explanation for the outcome without opening `claude --debug` | Set one plain `systemMessage` sentence (at most 200 B, `§8` M3) on the deny or block, for any event where it is not discarded (`§3.1`); never on a pass |
| A hook prints on a pass or skip path | Hard | A transcript attachment per call, or the text read twice (`§8` M4, M5) | Exit 0, empty stdout and stderr; one field per sentence |

______________________________________________________________________

## §R — Remediation Map

| Check-ID | Failing pattern | Correct fix | Fix-owner |
| --- | --- | --- | --- |
| C-HK01 | Stdout has leading or trailing non-JSON text | Remove the profile echo or debug print; gate any profile output on `[[ $- == *i* ]]` | hook-author |
| C-HK02 | Event-specific field written at the top level | Move the field under `hookSpecificOutput`, per `§3.3`'s row for the firing event | hook-author |
| C-HK03 | Field name does not match this file's schema tables | Rename the field to the exact name in `§3.1` or `§3.3` | hook-author |
| C-HK04 | No `systemMessage` on a deny or block | Add one plain `systemMessage` sentence of at most 200 B (`§8` M3) | hook-author |
| C-HK05 | Script exits 1 (or another non-2 code) expecting a block | Change the exit code to 2 on the blocking path | hook-author |
| C-HK06 | Script assumes exit 2 blocks a non-blocking-capable event | Rewrite the script's logic to match that event's actual `§4.5` fallback behavior | hook-author |
| C-HK07 | Script relies on a non-2, non-zero exit code to block | Use exit 2 for blocking, or valid schema-passing JSON if the event supports JSON-only control | hook-author |
| C-HK08 | A reachable exit-code or stdout branch does not match `§4.8`'s prediction | Trace the discrepancy to the specific `§4` rule being violated and correct the script's exit code or JSON | hook-author |
| C-HK09 | Hook registered under an event whose `§3.3` row lacks the intended field | Re-register under the correct event, or change the intended mechanism to one the event actually supports | hook-author |
| C-HK10 | `tool_input` field name or path handling does not match `§2.3` | Correct the field name; normalize path separators before any comparison | hook-author |
| C-HK11 | `matcher` set on a no-matcher-support event | Remove the matcher, or confirm the event genuinely supports one per `§1` | hook-author |
| C-HK12 | `settings.json` hooks block is not a two-level array structure | Rewrite to `hooks.<Event>[].hooks[]`, arrays at both levels, per `§6.1` | hook-author |
| C-HK13 | `if` set on a handler for a non-tool event | Remove `if`; the handler never runs while it is present on that event | hook-author |
| C-HK14 | Unquoted shell variable in a `command`-type handler | Quote every variable expansion (`$VAR`) | hook-author |
| C-HK15 | Bare relative command name relying on ambient `PATH` | Use `${CLAUDE_PROJECT_DIR}`, an absolute path, or exec form with `args` | hook-author |
| C-HK16..C-HK23 | The check in `§C` "Message contract" fails | Apply the cited `§8` rule to the output site | hook-author |

______________________________________________________________________

## §F — Code of Conduct

Prescriptive sequence for authoring a new hook script, or auditing an existing one, against this
standard:

01. **Identify the target event** from `§1`'s glossary, and confirm whether it supports a
    `matcher` before writing any registration entry.

02. **Read the event's input schema** (`§2.1` and `§2.2`, plus `§2.3` for a tool event) and write
    the script to consume exactly those field names — never a guessed or remembered name from a
    different event.

03. **Decide the decision mechanism the script needs** (block, allow, deny, inject context,
    display, and so on) and confirm the target event's `§3.3` row actually supports that mechanism
    before writing any output logic.

04. **Write the script's JSON output nested correctly**, per `§3.1` and `§3.3` — every
    event-specific field under `hookSpecificOutput`, never at the top level.

05. **Choose the exit code deliberately**, per `§4.3` and `§4.5` — exit 2 only for an intended
    block on a blocking-capable event; exit 0 for JSON-only control or silent success; never assume
    any other non-zero code blocks anything on its own.

06. **Capture and inspect the script's actual stdout** on a real run — confirm no shell-profile
    text, debug print, or trailing content precedes or follows the JSON object (`§P`'s first row).

07. **Register the hook in `settings.json`** per `§6.1` and `§6.3` — correct array nesting, correct
    handler type, `if` only on the five tool events it applies to, `command` using
    `${CLAUDE_PROJECT_DIR}` or an absolute path.

08. **Walk `§4.8`'s decision tree against every exit-code and stdout branch** the script can
    actually produce, confirming the predicted behavior matches what `claude --debug` shows.

09. **Run `§C` in full.** Every Hard check must pass before the hook is treated as correct; every
    Soft check should be reviewed and either satisfied or consciously accepted as a quality
    trade-off.

10. **Scan `§P` for every documented pitfall** relevant to the event and handler type used;
    confirm none apply, or apply the matching `§R` fix.

11. **Check `§7` for any version-gated behavior the script depends on**, and confirm the running
    Claude Code version actually supports it before relying on it in production.

12. **Audit each output site against `§8`.**

______________________________________________________________________

## §E — Examples

### E.1 — `PreToolUse` deny via JSON, versus a mis-nested field that is silently dropped

**Correct** (block-`rm`-`-rf` example): the script reads
`tool_input.command`, and on a match emits nested JSON with exit 0:

```json
{
  "hookSpecificOutput": {
    "hookEventName": "PreToolUse",
    "permissionDecision": "deny",
    "permissionDecisionReason": "block-rm: denied (rm-rf) - command `rm -rf .laiath/tmp/x` is destructive.\nNEXT: delete the files one by one with a narrower command, or move them to a scratch directory."
  }
}
```

Claude Code reads the decision, blocks the tool call, and shows Claude the
`permissionDecisionReason` as the reason it was denied (M1 shape).

**Incorrect** — the same decision, written with `permissionDecision` at the top level instead of
nested inside `hookSpecificOutput`:

```json
{
  "permissionDecision": "deny",
  "permissionDecisionReason": "Destructive command blocked by hook"
}
```

**Violation:** this still parses as valid JSON and passes basic parsing, but `permissionDecision`
is not a recognized top-level field for `PreToolUse` — Claude Code silently drops it with no error,
and the tool call proceeds through the normal permission flow as if the hook had said nothing.
Fails C-HK02.

### E.2 — Blocking on exit 2, versus the exit-1-blocks misconception

**Correct** (protected-files example): the script matches a
protected path and exits 2 with a reason on stderr:

```bash
if [[ "$FILE_PATH" == *".env"* ]]; then
  echo "protect-files: blocked (env-file) - $FILE_PATH matches protected pattern '.env'." >&2
  echo "NEXT: edit .env.example instead, or ask the owner to change the file." >&2
  exit 2
fi
exit 0
```

Claude Code blocks the edit before it runs and passes the stderr message to Claude as feedback (M1 shape).

**Incorrect** — the same intent, written assuming exit 1 is "the failure code" and will block:

```bash
if [[ "$FILE_PATH" == *".env"* ]]; then
  echo "Blocked: $FILE_PATH matches protected pattern '.env'" >&2
  exit 1
fi
exit 0
```

**Violation:** exit code 1 does not block `PreToolUse` on its own, and there is no JSON on stdout to
carry a decision either. Per `§4.4`, this becomes a non-blocking error — the transcript shows
`Failed with non-blocking status code:` plus the stderr text, and the edit proceeds unblocked.
Fails C-HK05 and C-HK07.

### E.3 — Combining hooks: a deny does not stop a sibling's side effect

**Setup** (combine-hooks example): two `PreToolUse` handlers under
one `Bash` matcher group — a logging hook that appends every command to a log file and exits 0
unconditionally, and a guardrail hook that exits 2 on `rm -rf`.

**Incorrect assumption:** authoring the guardrail hook on the belief that its `deny` will prevent
the logging hook's write for the same denied command.

**Correct understanding:** both hooks run in parallel on the same input; the guardrail's `deny`
blocks the command, but the logging hook's write to the log file still happens, since it already
ran to completion before the results were merged. A script or reviewer that expects the log entry
to be suppressed by the sibling's deny has misread the contract. Fails no `§C` check directly (this
is a design-awareness pitfall, not a JSON or exit-code defect) but is exactly the failure `§P`'s
"a logging hook assumes a sibling deny will suppress its own side effect" row names.

______________________________________________________________________

## §Z — Closing Gate Digest

> **CRITICAL-GATE — Stdout must be clean, correctly nested JSON, or the output silently fails to
> arrive.** Before shipping any hook script, confirm two things about its stdout on a real run: (a)
> stdout contains only the JSON payload — no debug `echo`, no shell-profile banner text, nothing
> before the opening `{` or after the closing `}` — and (b) every event-specific field
> (`permissionDecision`, `additionalContext`, `updatedInput`, and so on) is nested inside
> `hookSpecificOutput`, never written at the top level. Violating either produces a silent failure
> with no error surfaced anywhere a normal session shows: leading text before the JSON makes Claude
> Code treat the *entire* stdout as plain text on exit 0 (the JSON is discarded, and nothing appears
> in the transcript — only the debug log records the parse attempt); a field placed at the wrong
> nesting level still parses as valid JSON, so schema validation passes, but Claude Code silently
> drops the misplaced field with no error at all. Satisfied-state signal: piping the hook's actual
> captured stdout through a JSON parser (`jq .` or `python -m json.tool`) succeeds with zero leading
> or trailing bytes outside the object, and grepping the parsed structure confirms every
> event-specific field lives under the top-level `hookSpecificOutput` key, verified against `§2`
> and `§3` below.

> **CRITICAL-GATE — Exit code 2 is the only code that blocks unconditionally; no other exit code,
> and no JSON payload alone, can substitute for it.** Before assuming any exit code blocks a tool
> call, a prompt, a stop, or any other blockable action, confirm against `§4`'s decision tree: only
> exit code 2 blocks a blocking-capable event, and it blocks even when valid JSON on the same stdout
> says something else (a JSON `permissionDecision: "allow"` on exit 2 is still a deny). Any other
> non-zero exit code (1, 3, 127, and so on) does **not** block by itself — it produces a
> non-blocking error unless valid, schema-passing JSON is present, in which case the JSON's decision
> fields are honored in full and the exit code is ignored entirely. Treating exit code 1 as "the
> failure code, so it must block" — the conventional Unix assumption — silently fails to block the
> action the script intended to stop. Satisfied-state signal: for every exit code the hook script
> can produce, `§4`'s decision tree correctly predicts the resulting behavior, confirmed by running
> the script directly against a sample JSON input for each exit-code branch and inspecting
> `claude --debug` output for the actual outcome.

> **Self-compliance (`§8`).** Confirm the output meets M1-M7 (`C-HK16`..`C-HK23`).

______________________________________________________________________

## §V — Changelog

| Version | Date | Changes |
| --- | --- | --- |
| 0.1 | 2026-11-25 | Added `§8` (M1-M7) and `C-HK16`..`C-HK23`; `systemMessage` on a deny or block only; `§4.2`, `§E`, `§Z` aligned. |
| 0.0 | 2026-09-14 | Initial LAIATH version: path aliases resolved to LAIATH's real layout, the `session-io-standard.md` companion-file dependency removed (file doesn't exist in LAIATH), and the changelog-archive scheme created under docs/standards/. |
