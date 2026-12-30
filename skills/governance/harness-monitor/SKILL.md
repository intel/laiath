---
name: harness-monitor
description: Launch the local harness monitor web page (`scripts/local_monitor.py`, shipped in this skill) for the current Claude Code session and give the user its http://127.0.0.1:<port>/ link, with a selectable port. Use when the user asks to open/start the harness monitor. NOT for regenerating the flow model (use harness-monitor-flow) or cost analysis (harness-run-analysis).
---

# Harness monitor launcher (S-594)

## 0. When to use

The user wants to watch the current LAIATH Claude Code session (phases, agents, validation) in a browser.

## 1. Usage

`python skills/governance/harness-monitor/launch.py [-r] [--host ADDR] [--tls-cert PEM --tls-key PEM | --tls-self-signed] [--port N] [--task DIR] [--state-dir DIR] [--open] [--no-wait] [--keep-old]`
`python skills/governance/harness-monitor/launch.py -stop [PID]` (alias `--stop`) / `--list`

- The monitor is `scripts/local_monitor.py` next to `launch.py` (no external checkout or env var needed). `--host` defaults to `127.0.0.1` across `launch.py`, `local_monitor.py`, and `server.py` (IPv6 addresses such as `::1` use `AF_INET6` and emit bracketed `http://[::1]:<port>/` URLs; a non-loopback bind is refused unless `--tls-cert` and `--tls-key` are given, then the page is served over `https://`).
- Non-loopback consent: the monitor serves task state without a login, so `launch.py --host <non-loopback>` with no TLS flags exits **6** before spawning and prints `NONLOOPBACK-NEEDS-CONSENT host=<h>` with three routes: (a) an SSH tunnel to the loopback monitor, (b) `--tls-cert`/`--tls-key` with a certificate you supply, (c) `--tls-self-signed` (a throwaway 24 h untrusted certificate under `.laiath/tmp/monitor-tls/`, never committed; honoured only with env `LAIATH_MONITOR_LAN_APPROVED=<d-id>` naming a `decide.py` record the user answered with Allow, else exit 6 `LAN-NEEDS-APPROVAL`). When the child itself exits 2, the launcher stops at once and prints the child's last `error:` log line instead of retrying ports.
- Task binding without `--task`: `launch.py` lists the active tasks of the checkout (`task.json` status `in_progress`, updated within 24 h, plus the session pointer's task; a child of an epic collapses to its parent). One task or one epic family is bound without a question. Two or more unrelated tasks make it exit 5 printing `TASK-CHOICE` and `<n>. .laiath/tasks/<name>` lines and start nothing: main tells the user the list and relaunches with `--task <chosen>` (the same notify rule as the non-loopback bind). `--task` always wins; env `LAIATH_MONITOR_TASK_BIND=off` skips the rule (tests).
- `--repo` passed to the monitor is this LAIATH checkout; `--task` defaults to the session's task (the session task pointer `.laiath/.sessions/<sid>.task`; legacy `.laiath/.current-task` only without a sid).
- The server is spawned detached (no shell); output goes to `<state-dir or tempdir>/monitor-<port>.log`. The script waits up to
  15 s for the page, then prints `MONITOR_URL http://127.0.0.1:<port>/` plus pid and a stop hint. Give that URL to the user.
- Read-only with respect to the Claude workspace.
- Conversation isolation: `launch.py` resolves the session id (`CLAUDE_CODE_SESSION_ID`, `CLAUDE_SESSION_ID`, `LAIATH_SESSION_ID`, in that order) and passes `--session-id` to `local_monitor.py` / `server.py`. The monitor then follows only `<sid>.jsonl` of the project dir (and its compact chain), shows only the task of that session's pointer (the chain's session ids newest to oldest, then the launching id; no legacy `.current-task`, newest-session or newest-`task.json` fallback), keeps its state under `.laiath/tmp/harness_monitor/<project slug>/<sid>/`, and reports `session_id` in `/api/health`. Without a session id `launch.py` prints a warning and the monitor follows the newest transcript.

## 1b. Module map (`scripts/`) and tests

- `collect.py` - builds the snapshot from transcripts, telemetry, task files (cost is estimated from usage when no telemetry, labelled `est.`; local page refreshes every 5 s).
- `flow_state.py` - maps activities onto flow nodes/edges (state, counts).
- `flow_verify.py` - checks `flow.json` against the LAIATH md sources (drift); always invoke `python skills/governance/harness-monitor/scripts/flow_verify.py --laiath .` directly so its exit code is checked without pipe or `|| true` masking.
- `problems.py` - per-problem grouping/rows for the problems section.
- `server.py` - collector thread + HTTP (`/api/state`, `/api/health`).
- `render_static.py` - self-contained html with the snapshot embedded (`--once`; `--single-file` inlines vendor js/css and the files wrappers into the one html, no sibling `vendor/` or files dir, for the epic-end finish page named in the PR; `local_monitor.py --once --single-file --out <html>` passes it on).
- `local_monitor.py` - local-run entry (this launcher spawns it).
- `llm_backend.py` - LLM backend panel helpers (snapshot key `llm`; `reference.md` section 3): `backend_info` (cloud, local or hybrid from `run_config.json`, model, server host; hybrid adds the cloud side keys), `hybrid_local_id` (the local model id of a hybrid run: the one rule for the cost exclusion and the turns split), `request_stats` (decode tok/s, TTFT, latency p50/p95, per (agent type, model), plus per-side `by_backend` in hybrid, from the telemetry requests; the page's agent-type table has a `model` column), `parse_metrics` and `server_load` (one vLLM `/metrics` poll per collect, local and hybrid backends, 3 s timeout; a failed poll is a short "unavailable" note, never an error), `turn_stats` (API turns main / sub / unattributed, input / output token totals, plus a cloud / local split `by_backend` in hybrid, from the request list the cost section already builds: one pass, no extra read; snapshot key `llm.turns`). No model name, host or port is hardcoded: all values come from `run_config.json` and telemetry.
- `pr_lines.py` - PR line count for the final page (snapshot key `pr`; `reference.md` section 3): counts `artifacts/resolve.diff` (the patch the PR is opened from) once per file version; effective = added minus tests, comments and blank lines, split into code (source files, `code_path_globs`) and other (docs, data); the card shows effective code / added; every rule is data in `pr_lines_rules.json` (test and code path globs, per-extension comment syntax, test region and hunk-context regexes), no language literal in code.
- `epic_view.py` - read-only `epic` snapshot section: stage x session rows of an epic from the parent's `handoff.json`, sessions bound to rows by `first_ts` window (unbound ones shown), cost/span roll-up; see `reference.md` section 3, key `epic`.
- `perf_view.py` - read-only `perf` snapshot section (page section "Perf profiling & tuning"): the epic's perf entry of `handoff.json` (`perf.metrics`, `perf.followup.rounds`) plus the perf child's `platform-derived.json` give per point the roofline, target (% of roofline), measured, % of roofline now, gap to roofline, gap to target and the first measured %; also the pipeline steps, optimization rounds (before/after %, gain, commit) and the latest profiling hotspot table. Tests: `test_harness_monitor_perf.py` (fixture `perf_fixtures.py`).
- Perf section detail (penalty, prefill / decode phases, live profiling panel, loop rounds and flow lane, `perf_live.py`, `perf_flow.py`): `reference.md` section 3.5.
- `flow.json` - harness flow model (synced via S-593 `harness-monitor-flow`).
- `static/index.html` - the page.

New tests: `test_harness_monitor_turns.py` (`llm.turns`), `test_harness_monitor_prlines.py` (`pr`), `test_harness_monitor_hdrcards.py` (header cards `api turns`, `tokens`, `lines of code`), `test_harness_monitor_llm.py` / `test_harness_monitor_llmsection.py` (hybrid backend split, model column), `test_harness_monitor_docs.py::test_reference_states_hybrid_llm` and `::test_reference_states_hybrid_header` (hybrid header cost cloud only, cloud / local turns and tokens).

Tests: smoke `python -m pytest skills/governance/harness-monitor/tests -m "not heavy" -q` (no Chrome, node, server or subprocess; a guard in `tests/conftest.py` fails an unmarked test that starts one); full `python -m pytest skills/governance/harness-monitor/tests -q`. Design/internals: `reference.md`.
An external caller may consume this directory as a sparse checkout; that wiring is outside this repo.

## 2. Port selection

- `--port N` given and busy: exit non-zero with a message (no fallback). Pick another port.
- Omitted: start at 18799 and take the first free port, trying up to 20 ports.
- Pick and spawn run under a lock file (`harness-monitor-sessions/port.lock`, stale after 60 s). The launcher confirms the child's own `listening on <N>` log line equals the picked port before it probes the page; an auto-picked port whose bind failed is retried on the next port, an explicit `--port` exits non-zero.

## 3. Stopping

Each launch is recorded in a per-session registry (`<checkout>/.laiath/tmp/harness-monitor-sessions/<session id, non-[A-Za-z0-9_-] replaced by `_`, or default>.json`,
printed as `session registry: <path>`). Re-running a plain launch reuses this session's live monitor: it stops nothing, prints its `MONITOR_URL` and the options (`--port`/`--task` only apply with `-r`). `-r`/`--restart` stops this session's monitors and starts a new one; `--keep-old` starts another next to the running one.
`launch.py -stop [PID]` stops one recorded monitor or all of this session's (no pid needed); `--list` shows them.
Raw fallback: `taskkill /PID <pid> /F` on Windows, `kill <pid>` elsewhere.
The server also exits by itself after 12 h (`server.py` `--max-hours` default); relaunch to keep watching.

## 4. Relationship to external-run monitors

This launcher is for the local interactive session only (default 18799). Monitors started by an external caller are wired by that caller.
Flow model sync: S-593 `harness-monitor-flow`.
