---
type: design
---
# Long validation runs: time-limit inventory, history, mechanism

Status: normative for the harness flow. Source: the investigation of a lost long headless validation run (limits TL-1..TL-14, history H-1..H-5, the recovery steps below).

Background: a headless harness-test run lost about 10 h. A background `validation_status.py run <task> --remaining` sweep was stopped mid-case (TL-3), the remote GPU process survived, and the box guard then aborted every later GPU case on that orphan (`INFRA-ABORT box-cotenant`).

## 1. Limits that can kill a long `validation_status.py run`

Each row is a limit on a headless harness run, with its evidence. TL-1..TL-9 are the original inventory; TL-10..TL-14 were added in later reviews.

| TL | limit | evidence |
|---|---|---|
| TL-1 | Bash foreground timeout: default 120 s, cap 600000 ms; at its timeout a foreground call is moved to the background and keeps running (exit 0 on completion) | `.claude/agents/runner.md` item 12 (the `timeout: 600000` parameter) encodes the cap. |
| TL-2 | Claude Code 2.1.311 auto-backgrounded a foreground Bash that exceeded its timeout and stopped it 30 min later. This is the origin of the "30-min background limit" wording: Claude Code itself, not a repo hook. A later measurement (Claude Code 2.1.353, constant C6 of `docs/harness/waiting-time-playbook.md`) shows the moved call keeps running unless it was started with `run_in_background`, so treat the 30-minute stop as the behaviour of that older version. | a runner transcript of that run: "moved to the background ... If it is still running after 30m in the background, it will be stopped"; the call launched 13:23:49 and ended with exit 144 at 13:53:36. |
| TL-3 | An explicit `run_in_background` Bash is stopped when its own `timeout` elapses ("stopped after reaching its background time limit", note "start it again with run_in_background and a longer timeout"). | Two background sweeps with `timeout: 600000` were killed exactly 10 min after launch (13:37:34 -> 13:47:34 mid-case, and 13:33:53 -> 13:43:53). The sweep was killed at 10 min, not 30 (the runner misreported it). |
| TL-4 | Claude Code denies foreground `sleep N; <cmd>` polling ("Blocked: sleep followed by ... use Monitor with an until-loop"). | It contradicted the old `CLAUDE.md:35` (a foreground sleep then `tail`) and the external headless launcher's prompt (a foreground sleep poll). |
| TL-5 | Headless main turn end: a background Bash is killed about 5 s after `end_turn`. The guard's Stop branch is registered on Stop only, not SubagentStop. A subagent's background Bash survived the subagent ending its turn. | `.claude/hooks/headless-goal-guard.py` (module docstring); `.claude/settings.json` Stop; the runner ended its turn 13:33:56, notifications woke it at 13:37/13:43/13:47/13:53. |
| TL-6 | A kill of the background shell SIGKILLs `validation_status.py` (the marker's pid is defunct), so the finally-unlink of `.validation-running.json` never runs; the runner card told agents not to relaunch while the marker names a run. The case child is started with `start_new_session=True`, so the shell's group kill does not reach it. | `validation_status.py`: the `finally` that unlinks `RUNNING_MARKER_FILE`, and the `subprocess.Popen(..., start_new_session=True)` call. |
| TL-7 | Per-case timeout in `validation_status.py`: none by default (`--timeout`); GPU recover child bound 420+60 s. | `validation_status.py`: the `--timeout` argument and its use in the case runner, and the GPU recover child bound. |
| TL-8 | Headless launcher: no pipeline `timeout()`; `TIMEOUT_HOURS` graceful force-stop kills the whole tree. ssh `ServerAliveInterval=15` x `CountMax=4` (about 60 s for a dead peer). | A headless launcher; `remote_client_exec.sh`. |
| TL-9 | Subagent wall time: no limit observed (one runner ran 13:13-13:53). The maximum background `timeout` was not observed (an open assumption). | The runner transcript of that run. |
| TL-14 | Foreground-to-background move of a long Bash call and the `wait` cap derived from it. | Moved to the waiting-time playbook (constants and measurement protocol); docs/harness/waiting-time-playbook.md. |
| TL-10 | Print mode waits for background tasks after the final result for at most 600 s (`CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS`). The headless launcher sets it to 0; a hand-run `claude -p` keeps 600 s. | A headless launcher. |
| TL-11 | `BASH_DEFAULT_TIMEOUT_MS` / `BASH_MAX_TIMEOUT_MS` move the TL-1 default and cap. | Claude Code environment variables; used by the guard's effective-timeout rule (`plan.md` section F). |
| TL-12 | The headless launcher closes claude's stdin (ending the session) 10 s after a `result` with no background task: closing stdin after the result. | A headless launcher; an unmet Stop block precedes `result`. |
| TL-13 | A headless launcher disconnect kills the resolve container (`--phase capture --capture-reason disconnect`). | A headless launcher. |

## 2. History of the foreground/background flip-flop

| H | commit | rule | why it failed (limit hit) |
|---|---|---|---|
| H-1 | `b90814876` (2026-09-28) | `headless-goal-guard`: a background Bash dies at headless turn end. | TL-5. A correct finding, but no long-run design came with it. |
| H-2 | `56ebc6d7c` (2026-09-30), `218f8d8ed` (2026-09-30) | `runner.md`: multi-case `--tier` in the FOREGROUND with timeout >= 60000 x est_min capped at 600000; `CLAUDE.md` headless foreground sleep poll. | TL-1 then TL-2 (the cap, then auto-background and the 30 min stop); TL-4 (the sleep poll is blocked). |
| H-3 | `5578ce629` (2026-10-24, run-67 follow-ups) | `runner.md`: very long calls use `run_in_background` + poll, because the foreground 600 s cap killed long sweeps. | TL-3 (background stopped at its own `timeout`), TL-5. |
| H-4 | `1379e4840` (2026-10-27) | Threshold cut, every tier2 call in the background (`93604eec3` was wording only). | TL-3: that run, `timeout: 600000`, killed 13:47:34. |
| H-5 | that run | Main's dispatch to a runner said "Foreground only (Bash timeout <=600000 ...)" while `runner.md` said background: two rule sources disagreed in the same run. | TL-1/TL-2 (foreground), then TL-3 (background). |

Root defect common to every version: the sweep process was a child of a Claude Bash call, so any limit on a Bash call (foreground cap, auto-background stop, background timeout, turn-end kill) was a limit on the sweep.

## 3. The mechanism: detached job + bounded re-attach

Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md.

The sweep never runs inside a Claude Bash call. `--detach` double-spawns a job worker outside the caller's process tree (stdin DEVNULL, stdout/stderr the job log, never the caller's pipe), then waits inline for at most the `--max` bound (default and cap: playbook constants). Every later observation is a `wait` call that returns before its own timeout. Claude-side processes are disposable observers: killing one never touches the worker, and any fresh agent re-attaches with `wait`.

### Status lines and exit codes

| line | exit | meaning |
|---|---|---|
| `JOB-STARTED pid=<p> log=<path>` | - | worker started (then behaves as `wait --max S`) |
| `WAIT-ATTACH pid=<p> max=<S>` | - | first line of every `wait`; shows the bound |
| `WAIT-DONE exit=<n> log=<path>` | `<n>` | job finished; same exit codes as a non-detached run (0-8, 75, 124); idempotent |
| `WAIT-RUNNING case=<id\|-> elapsed=<s>s log=<path>` | 9 | still running at S; call `wait` again |
| `RUN-ACTIVE job pid=<p> case=<id\|-> log=<path>` | 6 | `--detach` refused, a live job exists; use `wait` |
| `STALE-JOB cleared pid=<p> case=<id\|-> killed_case=<pid\|none>` | - | a dead job and marker were cleared before the new run |
| `JOB-LOST pid=<p> case=<id\|-> killed_case=<pid\|none> log=<path>` | 10 | worker identity dead with no exit code; recorded case group killed, job and marker cleared; report `INFRA job-lost` |
| `JOB-HUNG pid=<p> case=<id\|-> hb_age=<s>s log=<path>` | 10 | worker alive, heartbeat older than the stale limit in `validation_status.py`; nothing cleared or killed; report `INFRA job-hung` |
| `WAIT-NONE task=<task>` | 10 | no job file |

### Job file

`<task>/.validation-job.json`: `pid`, `pid_start` (process creation time, defeats pid reuse), `argv`, `log`, `started_at`, `heartbeat_at`, `case`, `child` (the worker's current subprocess group: case, sync, probe, recover or exec), `exit_code`, `ended_at`. The worker is the sole writer (tmp + `os.replace`, one lock, 30 s heartbeat); observers keep their own offset in `<task>/.validation-job.offset`. The marker `.validation-running.json` keeps its fields and gains `child_pid` + `child_start`.

### Case leader

Linux: the case runs under a `_leader` process (own session, `PR_SET_PDEATHSIG` SIGTERM, TERM/HUP -> `killpg` TERM, 5 s, KILL), so SIGKILL of the worker still kills the case group. If prctl cannot be loaded the leader prints `LEADER-NOPDEATHSIG` and the next `wait` (`JOB-LOST`) kills the recorded group. Windows: the bash child is assigned to a Job object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.

Assumption A-W1: Claude Code on Windows does not kill a process created with `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB` once the Bash call returns; probed by V17 and loud (`JOB-LOST`) when wrong.

## 4. Proof: every limit, why the design is immune, the test

| TL | why the design is immune | test (case) |
|---|---|---|
| TL-1 | Every validation call is `run/probe --detach` or `wait` and returns at most `--max` + about 5 s; the default max is below the default Bash timeout; the headless guard denies max + 30 s above the effective timeout and a non-detached run/probe; the launcher never holds the caller's pipe. | V01 `wait: bounded return`, `wait: default max 90`, `detach: launcher returns with piped stdout`; V14 same on Linux; V05 deny rows incl. `wait_timeout_too_short`; V17 (`over600=0`) |
| TL-2 | No call reaches its timeout (TL-1 row); a stopped observer shares no writable state with the worker (sole-writer job file, observer offset file). | V02 / V14 `killtree`; V01 `wait: concurrent observers both WAIT-DONE`; V17 |
| TL-3 | No background Bash is used for validation (the hook denies run/probe/wait with `run_in_background`); a killed observer does not affect the worker. | V05 `bash_background_denied`; V02 / V14 `killtree` |
| TL-4 | Waiting happens inside `wait` (a Python loop), never a shell sleep; every sleep-poll text is removed. | V06 gone-needles (the old sleep-poll texts); V05 guard texts |
| TL-5 | Nothing runs in a background Bash; the worker is in its own session, reparented away from the Bash shell, so a tree kill and a process-group kill of the shell both miss it; main's Stop is blocked while a live job exists and no background agent runs. | V14 `killtree-posix`; V02 `killtree-win`; V05 `stop_blocks_live_job` |
| TL-6 | The worker is never a Claude-side child; worker TERM/HUP kills the case group and unlinks marker and job state; worker SIGKILL is covered by PDEATHSIG (Linux) or the Job object (Windows); the next `run`/`wait` clears a dead marker or job. | V01 `stale`; V02 `leader-win`; V14 `leader-posix` (TERM, HUP, KILL) |
| TL-7 | The worker adds no timer; `--timeout` stays opt-in and is forwarded unchanged; the recover bound applies only to the recover child. | V01 `detach: argv forwarded` plus a multi-wait run outliving 3 `--max` windows |
| TL-8 | The run container's PID 1 exits and the kernel kills the whole pid namespace including the worker and its ssh; sshd ends the session; the remote watcher runs the dash-safe KILLCMD; an ssh drop mid-case stays the existing exit-255 INFRA path. | V15 `killgroup` (real dash in a container) + `watcher`; V08 watcher fakes; V04 INFRA regression |
| TL-9 | No Bash call and no agent is assumed to outlive the sweep: an agent that ends leaves the job running; who owns the wait after that is decided in `docs/harness/executor-vs-runner.md` (continuation `executor` on `wait <task>`). | V01 / V14 `reattach`; V17 |
| TL-10 | The worker is not a background task; Stop with a live job is allowed only when a background agent runs AND `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS` is `0`; otherwise Stop is blocked and main keeps observing in-turn. | V05 `stop_blocks_live_job_with_agent_when_bg_ceiling_set`, `stop_allows_live_job_with_running_agent`; V17 |
| TL-11 | The guard computes effective timeout = min(`tool_input.timeout` or `BASH_DEFAULT_TIMEOUT_MS` or 120000, `BASH_MAX_TIMEOUT_MS` or 600000) and denies max + 30 s above it. | test `wait_timeout_too_short_denied` (both env rows) |
| TL-12 | A `result` with no background agent cannot be emitted while a job is live: the Stop guard blocks the turn first; with a running agent the background-task list is non-empty and stdin stays open (closing stdin after the result). | V05 `stop_blocks_live_job_without_agent`; V17 |
| TL-13 | Same as TL-8: the pid namespace dies with the worker and its ssh client; sshd ends the session; the remote watcher kills the in-container group (headless launcher `disconnect` path). | V15 `WATCHER-OK case group gone` + `WATCHER-OK real-ssh case group gone` |

Rejected alternatives: per-case foreground calls driven by the agent (a single case runs up to about 2 h, longer than TL-1); `run_in_background` with a longer timeout (the cap is unknown and TL-5 kills it at turn end); a Claude Code `Monitor` until-loop (blocks the agent in a tool whose own limits are unmeasured, and is not available to the headless prompt contract); `nohup`/`setsid` in rule text only (no stale handling, no exit-code channel, not checkable).

## 5. Remote orphans and the box guard

### Remote orphan kill

RC-1: the old KILLCMD `kill -TERM -- -$p` runs via `docker exec ${CONTAINER} sh -c`, the container's dash, which rejects it (`Illegal number: -`); it was verified only on the host. The fix is `kill -s TERM -- "-$p"; sleep 5; kill -s KILL -- "-$p"` (parses in dash, bash and busybox), verified inside the container image by `tests/linux/killgroup_check.sh`. The pidfile becomes `<pgid> <sshd> <host>:<local>`. The remote watcher fires when the sshd session ends; a real-ssh check (`watcher_check.sh --real-ssh`) proves a SIGKILLed local ssh client leaves no in-container group. A grep test asserts no `kill -[A-Z]+ -- -` form remains in `scripts/*.sh`. When a Claude-side kill does not reach the worker, the remote process keeps its live owner and finishes (no orphan); kills that do reach the worker or case end the ssh client, which ends the remote group through the watcher.

### Box guard self-orphan recovery

BG-1: the guard that aborted is task-scoped driver code (`BOX_GUARD_ABORT reason=cotenant`, exit 75). BG-2: the recovery `remote_client_container.sh ensure` printed `ENSURE ok noop` while the container ran. Now `ensure` on a running, provisioned container reaps our own leftovers inside the container (`docker exec NAME sh -c`), and only there:

- Guard: the container name matches `harness-rc-*`, label `harness.build` equals NAME and `HostConfig.PidMode` is `""` (private pid namespace). Otherwise `ENSURE ok noop reap=refused:<label|pidmode>` and nothing is killed.
- Keep set: a pidfile's pgid is kept while its sshd or local owner is alive, or its owner is another harness container's session; kept ancestors keep their descendants; only processes started before the snapshot time are killed (TERM, 5 s, KILL).
- Output `ENSURE ok reaped n=<k>` (k > 0) or `ENSURE ok noop`.

A foreign process (another user on the shared GPU box) is outside our pid namespace and unreachable by `docker exec NAME`, so it is never killed.

### Recover-retry in `validation_status.py`

A `machine: gpu` case that exits 75 with a log line matching `^BOX_GUARD_ABORT reason=cotenant\b`, while `LAIATH_GPU_RECOVER` is set, runs the recover once. `ENSURE ok reaped n=<k>` with k > 0 prints `COTENANT-REAPED case=<id> n=<k>` and re-runs the case once (the record is the re-run's). Anything else prints `COTENANT-FOREIGN case=<id>` and records INCONCLUSIVE `driver-inconclusive` as before. At most one reap-retry per case run.
