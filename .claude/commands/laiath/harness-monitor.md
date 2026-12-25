---
description: "Launch, list, or stop the local harness monitor web dashboard for the active session."
---

# Harness Monitor

Launch the local harness monitor web page for the current Claude Code session and
give the user its link. Thin wrapper over skill S-594 `harness-monitor` — the
authoritative doc is `skills/governance/harness-monitor/SKILL.md`; read it if
anything below is unclear.

**Slash command**: `/laiath:harness-monitor [ -r | -stop [PID] | --list | stop [PID] | list ] [--port N] [--task DIR] [--state-dir DIR] [--open] [--keep-old]`

## Steps

### 1. Stop mode

If `$ARGUMENTS` starts with `stop` or `-stop`: run
`python skills/governance/harness-monitor/launch.py --stop [<pid>]` (no pid stops every
monitor this session started), confirm the port no longer answers, report, and end.

If `$ARGUMENTS` is `list` or `--list`: run `python skills/governance/harness-monitor/launch.py --list` and report it.

### 2. Flow drift check

Run `python skills/governance/harness-monitor/scripts/flow_verify.py --laiath .` (~0.1 s).
Exit 0: say nothing. Exit 3: still launch (step 3) and add the drift lines to the report,
plus: re-sync with S-593 (skill `harness-monitor-flow`) only when the monitor page's
`drift_kind` is `stale`; `skew`/`undecided` must not be re-synced from an older tree.
The check never re-syncs automatically and never blocks the launch.

### 3. Launch

Run from the repo root, passing `$ARGUMENTS` through unchanged:

```bash
python skills/governance/harness-monitor/launch.py $ARGUMENTS
```

- No `--port`: the launcher picks the first free port from 18799 (20 tries).
- `--port N` busy: it exits non-zero with no fallback — report that and suggest
  another port or omitting `--port`.
- `--task` defaults to the session's pointer (`.laiath/.sessions/<sid>.task`).
- Re-running with no `-r` reuses this session's live monitor: nothing is stopped or started; the launcher prints its `MONITOR_URL`, `already running (reused)` and the options (`-r`/`--restart` restarts, `-stop [PID]` stops, `--list`, `--keep-old`). `--port`/`--task` only apply to a new start (use with `-r`).
- `-r` stops this session's monitors, then starts a new one; `--keep-old` starts another next to the running one. The launcher prints `session registry: <path>`.
- Never pick a port a CI-hosted monitor already serves; the launcher's own range (from 18799) is safe.

### 4. Report

From the launcher output, give the user:

```
Harness monitor: http://127.0.0.1:<port>/
PID: <pid>   Log: <state-dir or tempdir>/monitor-<port>.log
Stop: /laiath:harness-monitor stop <pid>
```

Also show the launcher's options block (`-r` restart, `-stop [PID]` stop, `--list`, `--keep-old`, and that `--port`/`--task`/`--state-dir`/`--open` apply with `-r`); say when the monitor was reused.

If the launcher exits non-zero or prints no `MONITOR_URL`, show its stderr and
the tail of the log file verbatim; do not retry with different flags unasked.

## Related

- Flow model out of sync with the workflow md files: S-593
  `skills/governance/harness-monitor-flow/SKILL.md`.
