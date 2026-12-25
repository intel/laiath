---
name: live-capture
description: "Live-process evidence capture for LAIATH debugging on Linux and Windows (proc_snapshot.py): all-thread stacks of hung or running processes, run-under-debugger crash capture, live dprintf/cdb probes, and GPU dumps (Windows TDR, Linux xe devcoredump). Runs automatically on every case cap timeout, also when the case still moved, and on device-lost. Never attach on timing-race paths, external processes, or criterion/numerics failures."
---

# Live capture skill (S-595)

Script: `skills/debug/live_capture/proc_snapshot.py` (stdlib only, Python 3, Linux and Windows).
Raw tool output is kept verbatim in the out dir next to `summary.json` (schema `laiath.live-capture/v1`) and
`summary.md` (threads with the same stack grouped, top 8 frames). Read the raw files, not only the summary.

## Trigger Keywords

Use live capture instead of guessing whenever a process hangs, a request never completes, a server dies by signal or reports `DEVICE_LOST`, and logs alone cannot show thread state:
- The validation harness already runs capture on every case cap timeout, also when the case still moved, and on device-lost (`[validation_status] CAPTURE ...` line); read that capture dir first.
- Capture provisions its own tools on a fresh Linux host or container (`cap-copies`); when it cannot, the `CAPTURE` line names why (`reason=attach-failed/<why>[:<prov>]`).
- Do NOT attach on the race path of a timing race, to external host processes, or for criterion/numerics failures. A capture triggered after the event fired (any signal) is allowed (see `skills/debug/debug_decision_tree/SKILL.md`, section "When NOT to attach").

## Usage

```
proc_snapshot.py preflight [--json]
proc_snapshot.py launch --case-tag T --log FILE -- <cmd...>
proc_snapshot.py hang (--tree PID | --case-tag T) --out DIR [--samples 3] [--interval 2] [--budget 90] [--native] [--stdout-bundle]
proc_snapshot.py crash --out DIR [--throw] -- <cmd...>
proc_snapshot.py gpu --since EPOCH [--tree PID | --case-tag T] --out DIR [--interval 1] [--stdout-bundle]
proc_snapshot.py probe (--tree PID | --case-tag T) --at LOC [--at LOC ...] [--expr E ...] [--max-hits N] [--duration S] [--bt-all] --out DIR
```

- `preflight`: tools found (gdb / gdb-oneapi, eu-stack, procps, py-spy; Windows cdb, procdump, py-spy), CapEff/CapBnd bit 19 (`CAP_SYS_PTRACE`), `ptrace_scope`, PID 1 (`init=missing` warning), elevation, symbol path.
- `launch`: starts a command in the background with `LAIATH_CASE_TAG=T` and writes `laiath-case-T.pid`. **When the debug agent launches a process itself, it uses `launch --case-tag`** so `hang --case-tag T` finds the process and its descendants.
- `hang`: N samples (default 3, 2 s apart) of all-thread stacks (`/proc/<pid>/task/*` + `timeout -s INT` gdb / eu-stack / `py-spy dump`; Windows `procdump64 -mm` + `cdb -z` / `cdb -pv`, `--attach-timeout SECS` default 20). Threads are classified **spinning**, **blocked** or **GPU-wait** (`urEventWait`, `zeEventHostSynchronize`, `queueFinish`).
- `crash`: Linux runs under gdb with `catch throw` and `RUST_BACKTRACE=1`; Windows `procdump64 -e -ma` (`--throw`: `-e 1 -f E06D7363`), then `cdb -z <dmp> !analyze -v`.
- `gpu`: Windows runs `gather_tdr_info.py auto --since EPOCH --host-capture DIR`; Linux reads `/sys/class/devcoredump/devcd*/data` (root only, first wins; expiry 60 min on recent xe, generic default 5 min) or reports `gpu-spin` from `drm-cycles-*` growth in fdinfo when an LR SYCL kernel spins without a dump. Linux also reads xe page-fault lines from the kernel journal and, given a `ze_fault_trace` (`ZE_FAULT_TRACE_OUT`), names buffer and kernel: `gpu.json` key `xe_fault`, report `gpu/xe_fault.md` (see `skills/debug/xe_gpu_fault/SKILL.md`).
- `--stdout-bundle`: prints every artifact as base64 blocks for remote return.

Exit codes: `0` ok/`none`, `3` partial/failed, `4` refused, `2` usage. Never trust the exit code alone; read `status` and `reason` on the final line, then raw files in `dir`:

```
LIVE-CAPTURE kind=<preflight|launch|hang|crash|gpu|usage> status=<ok|partial|failed|refused|none> dir=<DIR> summary=<DIR>/summary.json reason=<token|->
```

## Safety

- **Own processes only.** Targets are `--tree PID` or `--case-tag` processes (`no-own-target` refusal otherwise). Never attach to a process this task did not start.
- **Never kill a debugger.** Use `timeout -s INT`, resume `T`/`t` threads via `kill -CONT` (Windows `cdb -pv -p PID -c "~*m;q"`), recording `resumed: true`.
- **Crash once per request.** `crash` writes `crash.started` and refuses repeats (`reason=crash-once`) to avoid evicting shared cores.
- **Judge an attach from output text, never exit code.** Matches `Operation not permitted`, `Could not attach`, `No threads.`, `Permission denied`, `Win32 error`, `Access is denied`.
- **Privilege.** Must run at privilege >= target's (same user, same Windows integrity level).
- **When NOT to attach**: the race path of a timing race (the pause changes the timing before the event), external host processes, criterion/numerics failures. A capture triggered after the event fired does not perturb the race before it and is allowed for any signal (a timeout line, a deadline miss, a stated failure): it is one shot and detaches after the snapshot. See `skills/debug/debug_decision_tree/SKILL.md`, section "When NOT to attach", before you capture.
- Never write to a devcoredump `data` file (a write clears the dump).

## Container setup, Windows install & Auto-install

Full container flags, Windows installer options, and OS-specific auto-install details live in [references/setup-autoinstall-and-tunables.md](references/setup-autoinstall-and-tunables.md) (bare-host manual fallback: `embargo/skills/debug/live_capture_host_setup/SKILL.md`). Key contracts:

- **Container ptrace copies (`cap-copies`):** Linux containers run with `--init --cap-add=SYS_PTRACE` and keep `setcap cap_sys_ptrace+ep` copies of `gdb`, `eu-stack`, and `py-spy` in `/opt/harness-ptrace/bin` (`LAIATH_CAP_DIR`). When `cap-copies` cannot provision them at runtime, the `CAPTURE` line names why (`copies-no-sudo`, `copies-no-new-privs`, `copies-no-capbnd`, `copies-no-tool`, `copies-no-setcap`, `copies-setcap-failed`; `cap-eff`, `present`, `installed` when ready), never a silent proc-only capture.
- **Auto-install switch, cap & lock:** `LAIATH_DBG_AUTOINSTALL` (`1`/`on`/`yes`/`true`/unset = on; `0`/`off`/`no`/`false` = `disabled`) and `LAIATH_DBG_INSTALL_CAP` (default `300` s on `preflight`, `60` s at default `hang`/`crash` budget). Concurrency marker `<tool>.json` lives under `<cache root>/dbgtools/autoinstall` (default `.laiath/cache/dbgtools/autoinstall`, override `LAIATH_CACHE_DIR`).
- **Auto-install report reasons:** `AUTOINSTALL tool=<t> result=<present|installed|failed|skipped|disabled> reason=<T> secs=<n.n>` (also in `summary.json` `preflight.autoinstall`), where `reason` is `-` for installed or one of `disabled`, `marker`, `no-marker`, `budget`, `timeout`, `network`, `install-failed`, `not-found-after-install`, `no-root`, `no-package-manager`, `no-pip` (plus `cap-copies` reasons above).

## Probe: did the code reach this point

```
proc_snapshot.py probe (--tree PID | --case-tag TAG) [--image NAME] --at LOC [--at LOC ...] [--expr E ...] [--max-hits N] [--duration S] [--bt-all] --out DIR
```

- Bounded live gdb `dprintf` (Linux) or cdb print-and-continue breakpoint (Windows); defaults `--max-hits 20`, `--duration 60`, symbol or `file:line` only (`*` raw addresses refused `raw-address`). Never auto-installs or kills a debugger (`no-debugger` -> `partial`, exit 3); always resumes paused processes; writes `hits.jsonl`, `summary.json`, and `probe-died-<tag|pid>.json` (`probe-died-before` refusal if target exited).
- `--bt-all` (the moment probe): dumps every thread's stack per hit into `<out>/moment-<n>.txt` (`moments: [{n, loc, threads, file}]`) to inspect the failure-handling point after a deadline or join miss (read the engine's `CAPTURE kind=moment` dump first). `reason=bad-location` or `hits=0` (`end=duration`) means "LOC not resolvable or not reached in that window", never "no miss" or a hang verdict.
- Never probe on the race path of a timing race or on external processes; a one-shot (`--max-hits 1`) probe triggered after the event fired (any signal) at the failure-handling point is allowed.

## Harness integration

- On a validation case timeout, or when the case log (or a declared `SERVER_LOG`) shows `DEVICE_LOST` or a signal death, `validation_status.py` captures BEFORE killing the process (`hang`, plus `gpu --since <run start>` on device-lost/signal death, plus `crash-excerpt.txt` and `rerun.txt` on signal death) into `<task>/runs/<case>-<stamp>-capture/`:
  `[validation_status] CAPTURE kind=<hang|devlost|crash> status=<ok|partial|failed|refused|none> dir=<repo-rel> summary=<repo-rel|-> reason=<token|->`
- **Reason grammar:** `reason=attach-failed/<why>[:<prov>]` (e.g. `attach-failed/no-cap-sys-ptrace:copies-no-sudo`).
- **Moment line:** Engine `[laiath] DEADLINE-MISS` blocks produce `[validation_status] CAPTURE kind=moment status=<ok|partial|failed|unknown> dir=<capture dir>/moment ...` and `moment-<n>.txt` files.
- **Timeout signal:** Self-timed-out cases emit `[validation_status] TIMEOUT-SIGNAL source=exit rc=<n>` (rc 124/137/143 or -9/-15) or `[validation_status] TIMEOUT-SIGNAL source=driver line=<first 120 chars>` for case-log lines starting `[case] TIMEOUT`. Drivers handling their own timeout MUST print `[case] TIMEOUT <detail>` before any kill (`driver-timeout-line` lint).
- Harness cases run with `LAIATH_CASE_TAG=<case>-<stamp>-<hex>`, `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`, `RUST_BACKTRACE=1`, and `LAIATH_CAPTURE_BUDGET` (default 90 s). Drivers with separate server logs print `SERVER_LOG <path>` once after startup.

## Routing & Driver deadline

- **Routing:** `.claude/hooks/inject-subagent-context.py` appends `## Live capture route (S-595)` (`Triggers:`, steps, `Capture evidence:`) to `debug` dispatches/resumes matching hang/timeout/suspect/device-lost/crash/reach triggers (`.claude/agents/debug.md` "Live capture triggers"). `runner`/`executor` copies `CAPTURE`, `STUCK`, `CAP`, and `SUSPECT` lines and runs `proc_snapshot.py` only verbatim from a debug experiment; unhandled routed cases raise `live-capture-miss` in the monitor.
- **Driver deadline:** Prefer letting the harness case cap bound the run (no driver kill). If a driver truly requires its own deadline kill, print `[case] TIMEOUT <detail>` and run `python skills/debug/live_capture/proc_snapshot.py hang --case-tag "$LAIATH_CASE_TAG" --out "$CAPTURE_DIR"` (with `--budget` below remaining time) BEFORE the kill.

## Harness liveness

Read-only liveness probes (`sample`, `machine`) and tagged cleanup (`reap`):

```
proc_snapshot.py sample (--tree PID | --case-tag T) [--pids PID:START,...] [--server-log P]... [--log P]
proc_snapshot.py machine
proc_snapshot.py reap (--case-tag T | --pids PID:START,...) [--wait S]
```

- States (`<task>/runs/<case>-<ts>-liveness.jsonl` and `liveness.json`): `progressing`, `quiet-progressing`, `suspect` (`[validation_status] SUSPECT ...`), `stuck` (`[validation_status] STUCK ...`, evidence in `<capture>/evidence-<n>/`), `target-down` (`INFRA`).
- Reaching the case cap (`[validation_status] CAP ...`, default `max(3 x est_min, est_min + 30 min)`) without stuck evidence yields `INCONCLUSIVE` `timeout-no-stuck-evidence:<state>`, logging:
  `[validation_status] TIMEOUT after <s>s state=<state> moved=<names comma-joined, or -> ; no stuck evidence; process tree killed`:
  `moved=` is the comma-joined subset of `out`, `io`, `gpuc` from the last sample that reset the quiet timer (progress), `-` when no sample did. `progressing` / `quiet-progressing` with `moved=` set is not proof of case work: read the cap capture (`summary.json`, stacks) first, and threads spinning or blocked in a free, teardown or wait loop are a hang. After kill, `reap` logs `[validation_status] CLEANUP status=<clean|survivors> pids=<..>`. See [references/setup-autoinstall-and-tunables.md](references/setup-autoinstall-and-tunables.md) for all `LAIATH_LIVENESS_*` / `LAIATH_CAP_*` tunables.
