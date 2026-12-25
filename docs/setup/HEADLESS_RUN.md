# Running LAIATH headless (`claude -p`)

A headless run is a Claude Code session with no user at the keyboard, for example a CI launcher
harness build or a hand-started `claude -p "<goal>"`. Nobody can answer a question or install
something by hand, so in a headless run the agent sets up the environment itself and then reports
exactly what it installed.

## 1. Start a headless run

`LAIATH_HEADLESS_GOAL=1` marks a run as headless. Whoever starts `claude -p` sets it in the
launcher. Never set it in the `env` block of `.claude/settings.json`: that would turn every
interactive session headless.

```bash
cd <repo root>
export LAIATH_HEADLESS_GOAL=1
export http_proxy=<proxy-url> https_proxy=<proxy-url>   # when behind the proxy
claude -p "<goal>"
```

On Windows (PowerShell):

```powershell
$env:LAIATH_HEADLESS_GOAL = "1"
claude -p "<goal>"
```

Before the agent gets its first message, the `SessionStart` hook checks the environment. If
something is missing, the `<preflight-check>` block tells a headless agent to run the bootstrap
script below with `--approved`, without asking anyone. In an interactive session the same block
tells the agent to install nothing and to wait for you (see `PREFLIGHT_GUIDE.md`).

You can also run the script yourself before the run. It skips every step that is already done:

```bash
LAIATH_HEADLESS_GOAL=1 ./tools/setup/bootstrap_env.sh --approved      # Linux
tools\setup\bootstrap_env.bat --approved                                # Windows
```

## 2. What is installed automatically

### Linux: `tools/setup/bootstrap_env.sh --approved` with `LAIATH_HEADLESS_GOAL=1`

| Step | What it installs | Where | Skipped when |
|---|---|---|---|
| `python` link | symlink `~/.local/bin/python` -> host `python3` | `~/.local/bin` | `python` is already on PATH |
| Virtual environment | `.venv` made with `--system-site-packages`, so packages the image already ships (torch, transformers, ...) stay visible | `<repo>/.venv` | `.venv/bin/python` exists and runs |
| pip, when the host has no `python3-venv` | the venv is made `--without-pip`. pip comes from the host pip (`pip --python .venv/bin/python`) or, when the host has no pip either, from `https://bootstrap.pypa.io/get-pip.py` | `<repo>/.venv` | `python3 -m venv` works |
| Harness Python packages | everything in `requirements-harness.txt` (pyyaml, jsonschema, pytest, requests, pypdf) and their dependencies | `<repo>/.venv` | already installed |
| Rust | rustup with the Rust 1.88.0 toolchain (minimal profile) | `~/.cargo`, `~/.rustup` | `cargo` is on PATH and rustup has 1.88.0 (for example `/opt/rust` in the container images) |
| Crates | `cargo fetch --locked` for `laiath/Cargo.lock`, with a 15-minute limit. If it fails, the run only warns | `$CARGO_HOME` | already fetched |
| Intel oneAPI | the offline installer (DPC++/C++ compiler, oneDNN, TBB), installed silently in user mode. Accepting the EULA is part of the install | `~/intel/oneapi` (`LAIATH_ONEAPI_INSTALL_DIR`) | `icpx` is found |
| Environment file | `~/.config/laiath/env.sh` with `LAIATH_MODEL_DIR`, and the cargo and oneAPI paths. No secrets | `~/.config/laiath` | never skipped (rewritten) |

**Never installed headless** (they need sudo). These are listed as `skipped (headless, needs sudo)`
in the report:

- `apt-get install` of the missing system packages: git, cmake, ninja-build, python3-venv,
  python3-pip, curl, wget, the Intel GPU runtime (intel-opencl-icd, libze-intel-gpu1, libze1,
  libze-dev, intel-ocloc), clinfo, gh.
- `usermod -a -G render,video <user>`.

Put these in the image (the harness container images already have them) or install them by hand
from `PREFLIGHT_GUIDE.md`.

### Windows: `tools\setup\bootstrap_env.bat --approved`

| Step | What it installs | Where |
|---|---|---|
| Virtual environment | `.venv` (`--system-site-packages`) | `<repo>\.venv` |
| Harness Python packages | pip upgrade, then `requirements-harness.txt` | `<repo>\.venv` |

The Windows script only **checks** Rust (`cargo`) and oneAPI (`icpx`) and installs neither.
When one is missing, the report lists it as `not installed (manual)`.

### Other things a headless agent may fetch during the task

These are not part of the bootstrap script. `CLAUDE.md` ("Questions to the user", step 2)
allows them headless:

- Model weights, HF reference or oracle checkpoints, and datasets the task needs. They are
  downloaded from huggingface.co (or the `HF_ENDPOINT` mirror) into a user-writable directory,
  after checking the free disk space.
- A tool the task needs that is not in the list above. It goes into a user-writable directory
  or `.venv`, never with sudo (only `sudo -n`).

The agent names each of these in its final report too.

## 3. The install report

The script records every step as `installed`, `present`, `fetched`, `written`, `skipped` or
`failed`. At the end it prints the record, including when a step fails part-way:

```
=== [LAIATH] Install report (2026-11-20T23:57:33Z, exit 0, headless) ===
  - installed: virtual environment /work/repo/.venv (--system-site-packages --without-pip: no python3-venv and no host pip)
  - installed: pip into .venv from https://bootstrap.pypa.io/get-pip.py
  - installed into .venv (pip, requirements-harness.txt): PyYAML==6.0.4 jsonschema==4.26.0 pypdf==7.1.1 pytest==9.2.0 requests==2.34.2 ...
  - skipped (headless, needs sudo): apt-get install python3-venv
  - present: Rust 1.88.0 toolchain (/opt/rust/cargo/bin/cargo)
  - present: Intel oneAPI (/opt/intel/oneapi/compiler/2026.1/bin/icpx)
  - written: $HOME/.config/laiath/env.sh (LAIATH_MODEL_DIR, cargo and oneAPI paths; no secrets)
Install report written to $HOME/.cache/laiath-setup/bootstrap-report.txt
```

The report is also written to a file:

- Linux: `${LAIATH_SCRATCH_DIR:-~/.cache/laiath-setup}/bootstrap-report.txt`
- Windows: `%LAIATH_SCRATCH_DIR%` or `%LOCALAPPDATA%\laiath-setup\bootstrap-report.txt`

Bootstrap-only exception to the canonical temp rule (`.claude/rules/environment-and-shell.md`, "Temp & scratch (canonical rule)"): it runs before a checkout `.venv` exists.

The pip line names the exact versions that were added. It is a diff of `pip freeze` taken
before and after the install, so packages that were already there are not listed.

The headless agent copies the report block word for word into its final report, under
`## Environment installs`. If the script exits non-zero, the agent ends the run early and
reports the install report together with the work that is blocked.

## 4. When a headless run still stops early

- **An `[ask]` gap is listed.** This is a system install, such as a Python older than 3.10.
  The agent does not install it and ends the run.
- **The bootstrap script fails.** Common causes: no network or proxy, or a pip index that
  cannot be reached. The report shows `failed: step '<name>'`, and the steps after it did not run.
- **A needed input cannot be downloaded.** This applies to model weights or datasets.
  `CLAUDE.md`, "Questions to the user", step 16, covers this case (`INFRA-ABORT input-missing`).
- **The run reaches a credential or a secret.** Nobody can supply it. The agent does not guess it
  and ends the run with `INFRA-ABORT user-only <kind> <d-id>` as its last line (kind `credential` or
  `secret`), naming what is blocked (`docs/harness/option-pipeline-v2.md`, section "Headless
  user-only decisions and approvals"). A push of the task's own branch, a pull request create, an authorization
  question or claim-gate switch does not stop the run, and a merge, release, publish or force-push is reported as blocked work: see section 5.

## 5. Headless approvals

A headless run has no person to answer an authorization, so the run approves these itself and
carries them out within the task scope: a non-force `git push` of its own feature branch, `gh pr create`, an authorization question (`decide.py record --escalate
--user-only-reason authorization`), and the claim-gate switch. A claim gate that blocks work is
switched off with `python .laiath/scripts/claim_funnel.py flag <slice> --minutes N --reason "<denial
code or text>"` (a `<slice>` of S0-S5 or S7, not S6, not `*`; `--reason` of at least 15 characters; one call lasts at most 240 minutes, default
60; flag again for a longer run). Direct writes of `.laiath/.claim-gates-off`, `CLAIM_GATE_BYPASS`
and `claim_funnel.py mode` stay denied. Interactive sessions are unchanged.

Each approval leaves one row in `.laiath/.option-pipeline/gate/<session_id>.approvals.jsonl`, written
before the action runs (no row, no approval: the call is denied and the agent lists it as blocked).
Row fields: `v`, `ts`, `session_id`, `agent_id`, `agent_type`, `task`, `kind` (`approval` or
`bypass`), `source` (`Bash` or `AUQ`), `action`, `ref`, `command_sha256`, `slice`, `minutes`,
`reason`, `headless`. The command text is never stored. The directory is protected against a Write,
Edit or shell redirect; an interpreter rewrite is not blocked, so the file is tamper-evident, not
tamper-proof.

Final-report step. Before the final report the agent runs
`python .laiath/scripts/decide.py approvals [--task <task>]`, copies its output under a
`## Headless approvals` section (one line `none` when there are no rows), then runs the same command
with `--mark-reviewed`. `--mark-reviewed` closes the rows for the lister and blocks nothing; `check`
and `task-done-audit` list unreviewed rows as information only. Design and limits:
`docs/harness/option-pipeline-v2.md`, section "Headless user-only decisions and approvals".
