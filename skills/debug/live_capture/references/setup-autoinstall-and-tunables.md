# Live Capture — Container Setup, Windows Install, Auto-Install & Liveness Tunables

Extracted from [../SKILL.md](../SKILL.md) to keep the entry skill under the size budget.

## Container setup

Linux harness containers need `ptrace`; nothing else is relaxed.

- Run with `--init --cap-add=SYS_PTRACE`. Keep the default seccomp profile and the default apparmor profile: no
  `--privileged`, no `--security-opt`. `--init` gives a real PID 1 (zombie reaping, signals).
- Tools in the image: gdb (or the image's gdb-oneapi), `elfutils` (eu-stack), `procps`, `psmisc`, `libcap2-bin`,
  `python3-pip` and `py-spy`.
- With `--cap-add=SYS_PTRACE` the capability is in the bounding set, but it is not effective for a non-root
  `--user`. The image therefore keeps copies of `gdb`, `eu-stack` and `py-spy` in `/opt/harness-ptrace/bin` with
  `setcap cap_sys_ptrace+ep` on the copies only (file capabilities apply at exec, and pass Yama `ptrace_scope=1`).
  `preflight` picks the plain tools when CapEff has the bit, the copies when only CapBnd has it, and otherwise
  falls back to /proc-only evidence with `reason=no-cap-sys-ptrace`.
- A running container or a live box is provisioned by the capture itself on first use (Auto-install: the `cap-copies`
  step makes the copies when the privilege to make them exists). Images keep the copies built in, so nothing is needed
  at run time there. Where the privilege is missing (no `sudo -n`, `NoNewPrivs`, no `CAP_SYS_PTRACE` in the bounding
  set) the `CAPTURE` line names the reason (`copies-no-sudo`, `copies-no-new-privs`, `copies-no-capbnd`), never a
  silent proc-only capture. On a bare host without a container image, S-596 (`embargo/skills/debug/live_capture_host_setup` (internal only))
  is the manual form of the same step.

## Windows install

- `python skills/debug/live_capture/install_tools_windows.py` installs the tools in user scope (`--check` only
  reports): ProcDump into `%LOCALAPPDATA%\laiath-dbgtools\`, WinDbg (cdb) from an existing package or
  `winget install Microsoft.WinDbg --scope user`, and `python -m pip install --user py-spy`. It prints a
  `TOOLS cdb=... procdump=... pyspy=...` line. Install is required: a failed step (procdump download, pip, winget,
  or a tool still missing) prints one `RC_FAIL capture-tools: <step> failed (install https_proxy=<url|unset>)` line on
  stderr and exits 1.
- Proxy for the install only (this process and its pip/winget children; the user/machine env, WinHTTP and Internet
  Settings are never modified):
  - with a proxy: `python skills/debug/live_capture/install_tools_windows.py --https-proxy <proxy-url> --http-proxy <proxy-url>`
  - without a proxy: `python skills/debug/live_capture/install_tools_windows.py --direct` (drops any inherited
    proxy and sets `NO_PROXY=*`; winget keeps the system proxy)
  - no flag: the inherited `HTTPS_PROXY`/`HTTP_PROXY` applies.
- **No admin is needed**, except the HKLM WER/TDR registry items (listed by
  `embargo/skills/debug/gather_tdr_info_skill/check_registry.py` (internal only), e.g. DeleteLiveMiniDumps and the WER LocalDumps keys under
  HKLM); those are set once by an administrator.
- Tool resolution order: env `LAIATH_CDB` / `LAIATH_PROCDUMP` / `LAIATH_PYSPY`, then PATH, then
  `%LOCALAPPDATA%\laiath-dbgtools\`, then the WinDbg package directory.
- py-spy lags new CPython releases; when the default python is too new, point `LAIATH_PYSPY_TEST_PY` at a supported one.
- The tool privilege must be >= the target's: capture a process started by the same user at the same integrity
  level; an `Access is denied` from procdump means the privilege is too low.
- `proc_snapshot.py preflight` on Windows runs `check_registry.py`'s debugger and symbol-path checks.

## Auto-install details

When a needed tool is missing, `proc_snapshot.py preflight`, `hang` and `crash` try to install it once, then
re-resolve and use it. A failed install is never an error: capture continues with what it has and reports which tool
is missing and why. Needed tools: Linux `gdb`, `eu-stack`, `ps`, `py-spy`; Windows `procdump`, `cdb`, `py-spy`.
`gpu`, `sample`, `reap`, `machine` and `launch` never install.

- **Installer per OS and privilege:**
  - Windows (user scope, no admin): procdump download into `%LOCALAPPDATA%\laiath-dbgtools\`, py-spy with
    `pip install --user`, cdb with `winget install Microsoft.WinDbg --scope user`.
  - Linux root: one `apt-get install -y --no-install-recommends` for `gdb`, `elfutils` (eu-stack) and `procps`
    (+ `python3-pip` when py-spy is missing and pip is not importable), preceded by `apt-get update` when no apt
    lists exist. No `apt-get` on PATH gives reason `no-package-manager`. py-spy is `pip install --user`.
  - Linux non-root with passwordless sudo (`sudo -n true` exits 0): the same apt install runs as
    `sudo -n env <proxy vars from the environment> apt-get ...`; py-spy stays `pip install --user`. `sudo` is only ever
    called with `-n` (never prompts, never hangs).
  - Linux non-root without `sudo -n`: only py-spy via `pip install --user`; `gdb`, `eu-stack` and `ps` give reason
    `no-root`. A non-root process without CAP_SYS_PTRACE stays proc-only even after py-spy installs, unless the
    `cap-copies` step can run.
  - **`cap-copies` (Linux, after the tool installs, inside the same cap):** makes the ptrace-capable copies of `gdb`,
    `eu-stack` and `py-spy` in the cap dir (`/opt/harness-ptrace/bin`, `LAIATH_CAP_DIR`) with
    `setcap cap_sys_ptrace+ep` on the copies only, so a non-root user passes Yama `ptrace_scope=1` without lowering it.
    Order: CapEff already has the bit -> `skipped` / `cap-eff`; the bounding set lacks the bit -> `failed` /
    `copies-no-capbnd`; `NoNewPrivs` is 1 -> `failed` / `copies-no-new-privs`; no stack tool on PATH -> `failed` /
    `copies-no-tool`; every present tool already has a copy whose `getcap` shows `cap_sys_ptrace` -> `present`; no root
    and no `sudo -n` -> `failed` / `copies-no-sudo`; `setcap` missing and not installable (apt `libcap2-bin`) -> `failed`
    / `copies-no-setcap`; a copy, `setcap` or `install` step that exits non-zero -> `failed` / `copies-setcap-failed`;
    else `installed`. It never writes `kernel.yama.ptrace_scope` and never runs `sudo` without `-n`.
- **Switch:** `LAIATH_DBG_AUTOINSTALL` (`1`/`on`/`yes`/`true`/unset = on; `0`/`off`/`no`/`false` = `disabled`).
- **Bounds:** `LAIATH_DBG_INSTALL_CAP` (seconds, default 300) caps `preflight`; `hang`/`crash` cap is
  `max(0, min(LAIATH_DBG_INSTALL_CAP, budget - attach_timeout - 10))` (60 s at defaults). Step caps: apt update 120 s,
  apt install 240 s, pip 120 s, procdump download 120 s, winget 240 s; `< 5 s` remaining -> `failed`/`budget`.
- **Proxy:** `HTTPS_PROXY`/`https_proxy`, `HTTP_PROXY`/`http_proxy`, `NO_PROXY`/`no_proxy`.
- **Concurrency lock (marker):** `<tool>.json` in `%LOCALAPPDATA%\laiath-dbgtools\autoinstall\` (Windows) or
  `${XDG_CACHE_HOME:-$HOME/.cache}/laiath-dbgtools/autoinstall/` (Linux).
- **Harness-test job (`LAIATH-harness-test`):** non-root job containers ship `setcap` copies (`cap-copies` = `present`);
  per-build remote targets get `LAIATH_DBG_AUTOINSTALL=1`.

## Liveness tunables

| env | default | clamp | source | basis |
|---|---|---|---|---|
| `LAIATH_LIVENESS_INTERVAL_S` | 30 | >= 1 | design: one sample costs one /proc walk (or one exec call remote); 30 s keeps remote calls <= 2/min | cost of one sample: keeps remote exec calls <= 2/min |
| `LAIATH_LIVENESS_QUIET_S` | 600 | >= 2 x interval | inputs/build75-observation.md:8 ("about 10 min of silence is normal") | observed: about 10 min of silence is normal in a long case |
| `LAIATH_LIVENESS_CONFIRM_S` | 120 | >= 1 | design: two captures far enough apart that a moving computation changes threads or frames | gap between two captures: a moving computation changes threads or frames |
| `LAIATH_LIVENESS_TARGET_S` | 60 | >= interval | `_target_check` already caps one probe at 60 s (validation_status.py:3684) | one target probe call is already capped at 60 s |
| `LAIATH_CLEANUP_WAIT_S` | 60 | >= 1 | design: SIGKILL of a D-state thread can take seconds; bounded | a killed D-state thread can take seconds to leave |
| `LAIATH_LIVENESS_CPU_EPS` | 0.02 core | >= 0 | design: below one busy-poll thread (#75 showed 0.98 core) | below one busy-poll thread (a spin showed 0.98 core) |
| `LAIATH_MACHINE_IDLE_PCT` | 5 | 0-100 | display threshold only (idle vs busy label), never a verdict | display label only, never a verdict |
| `LAIATH_CAP_FACTOR` | 3 | number > 0, else default | prd R1 example: cap = max(3 x est_min, est_min + 30 min) | multiple of the case `est_min` that a healthy run does not exceed |
| `LAIATH_CAP_MARGIN_MIN` | 30 | number > 0, else default | prd R1 example (same formula) | fixed minutes added for a short `est_min` |

Other kept limits: `JOB_HUNG_S = 6 x JOB_HEARTBEAT_DEFAULT_S` (basis: six missed worker heartbeats; a report, never a verdict).
A driver's `--ready-timeout` has no default: wait until the server answers or its process exits, the case cap bounds the
run; an explicit value keeps its bound and runs `proc_snapshot.py hang` on the server first when it expires.
