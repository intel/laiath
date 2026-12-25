# LAIATH Pre-Flight Environment & Onboarding Setup Guide

Welcome to LAIATH! This document serves as the authoritative single source of truth for configuring your development environment, satisfying system prerequisites, and verifying hardware readiness on **Linux** and **Windows**.

---

## 📥 Installation Is Manual

No script installs anything for you. Detection (the session-start hook, `preflight.sh` / `preflight.bat`, `host_ready.py`) only reports what is missing and points to this guide; you read the commands below and run them yourself, in your own shell, after you decide each one is acceptable on your machine. Commands that need `sudo` ask for your password in your own terminal. Skip every step whose check command already succeeds. Steps 0-3 (Linux) / 1-3 (Windows) are enough to run the harness hooks, scripts and tests; the later steps are only for building or running the engine on this machine. Node.js is not needed.

Jump to: [Linux install](#linux-install-steps) · [Windows install](#windows-install-steps)

---

## 📋 System Prerequisites Checklist

| Component | Minimum Version | Required By | Check Command |
| :--- | :--- | :--- | :--- |
| **Git** | any recent version | Clone, optional profiling submodule | `git --version` |
| **Python** | 3.10+ (latest stable recommended) | Harness hooks, Laiath scripts, e2e test suite | `python3 --version` |
| **Rust Toolchain** | 1.88.0 (edition 2024) | Core inference engine (`laiath-engine`, `laiath-api`) | `cargo --version` |
| **Intel oneAPI** | Base Toolkit **2026.1.0** (only supported version) | SYCL/ESIMD kernels (`icpx`, `oneDNN`); on Windows also `ocloc` | `icpx --version` |
| **Intel Arc GPU** | Xe2+ (Xe3 / Panther Lake primary target) | Hardware acceleration & kernel execution | `sycl-ls` |
| **Compute Drivers (Linux)** | compute-runtime **26.05.37020.3** with IGC **2.28.4** (only validated version; includes `ocloc`) | GPU kernel dispatch and the AOT device link (`ocloc`) | `dpkg -l intel-opencl-icd intel-igc-core-2 intel-ocloc` |
| **Compute Drivers (Windows)** | current Intel Arc / Graphics driver | GPU kernel dispatch | `clinfo` |

On Linux, `ocloc` is not part of oneAPI 2026.1: it comes from the separate `intel-ocloc` package, so its version follows the compute-runtime pin above.

---

## 🐧 Linux install steps

Run repo-relative commands from the repository root (Ubuntu 22.04 / 24.04 shown).

### 0. Prerequisites you must already have

```bash
git --version                 # any recent git
python3 --version             # 3.10 or newer
curl --version
```

If one is missing (Ubuntu 22.04 / 24.04):

```bash
sudo apt update
sudo apt install -y git curl python3 python3-venv python3-pip
```

The system `python3` is only used once, to create `.venv` in step 2. Hooks and harness scripts must run with the venv interpreter (see "Make `python` resolve to the venv" in step 2), not with a system Python.

### 1. Git submodule (optional)

The only submodule is `skills/profiling/vtune-lite` (the profiling skill, `https://github.com/intel/vtune-lite.git`, declared in `.gitmodules`). Fetch it with `git submodule update --init skills/profiling/vtune-lite` only if you profile. llguidance/toktrie come from crates.io (Cargo.toml), not from a submodule.

### 2. Python virtual environment and harness packages (required)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-harness.txt
# requirements-harness.txt: pyyaml, jsonschema, pytest, requests, pypdf
# check
.venv/bin/python -c "import yaml, jsonschema, pytest, requests, pypdf; print('OK')"
```

**Make `python` resolve to the venv.** Hooks are registered as `python -I ...` and look `python` up on `PATH`; a system Python has none of the harness packages (`pyyaml` and others), and a hook that needs one then silently skips its check. Put the venv first on `PATH` in the shell that starts Claude Code:

```bash
export PATH="$PWD/.venv/bin:$PATH"     # run from the repo root; add to ~/.bashrc with the absolute path to make it permanent
# check: both must print the .venv path
command -v python; python -c "import sys, yaml; print(sys.prefix)"
```

If `python` or `python3` is not on `PATH` (or lacks the packages), call `.venv/bin/python` explicitly for every harness command, for example `.venv/bin/python .laiath/scripts/host_ready.py`.

Behind a proxy that does not answer, unset `HTTP_PROXY` / `HTTPS_PROXY`; behind one that does, export them first.

### 3. System build tools (needed to build laiath)

```bash
sudo apt update
sudo apt install -y git cmake ninja-build python3 python3-venv python3-pip curl wget gh
```

### 4. Intel GPU runtime (needed to run on an Intel GPU)

Install the validated stack: compute-runtime **26.05.37020.3** with IGC **2.28.4** (`ocloc` is the `intel-ocloc` package of the same release).

```bash
# 1. List the versions your apt sources offer; pick the 26.05.37020.3 entry (and the IGC 2.28.4 entry)
apt-cache madison intel-opencl-icd intel-ocloc libze-intel-gpu1 intel-igc-core-2 intel-igc-opencl-2

# 2. Install them at that exact version (replace <suffix> with the suffix madison printed), then hold them
sudo apt install -y libze1 libze-dev clinfo \
  intel-opencl-icd=26.05.37020.3-<suffix> libze-intel-gpu1=26.05.37020.3-<suffix> \
  intel-ocloc=26.05.37020.3-<suffix> intel-igc-core-2=2.28.4-<suffix> intel-igc-opencl-2=2.28.4-<suffix>
sudo apt-mark hold intel-opencl-icd libze-intel-gpu1 intel-ocloc intel-igc-core-2 intel-igc-opencl-2

# GPU device access; log out and back in afterwards (or run GPU commands as: sg render -c '<command>')
sudo usermod -a -G render,video "$USER"

# check
dpkg -l intel-opencl-icd intel-ocloc intel-igc-core-2 | grep '^ii'   # 26.05.37020.3 / 2.28.4
ocloc --version
id -nG | tr ' ' '\n' | grep -E '^(render|video)$'
clinfo | head -n 20
```

If your apt sources do not offer these versions, download the `.deb` files from the compute-runtime 26.05.37020.3 release at <https://github.com/intel/compute-runtime/releases> and install them with `sudo dpkg -i`.

### 5. Rust (needed to build laiath)

Installer: the official <https://rustup.rs> script. The compiler version is the one pinned by the repo in `laiath/rust-toolchain.toml` (currently `1.88.0`); `rustup` reads it, so a newer toolchain is not a substitute.

```bash
mkdir -p .laiath/tmp   # from the repo root
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o .laiath/tmp/rustup-init.sh
sh .laiath/tmp/rustup-init.sh -y --profile minimal --default-toolchain 1.88.0
. "$HOME/.cargo/env"

# optional components used by lint/format gates
rustup component add rustfmt clippy --toolchain 1.88.0

# check
cargo --version        # cargo 1.88.0
```

Fetch the crates (downloads, up to about 15 minutes on a slow network):

```bash
cd laiath && cargo fetch --locked && cd ..
```

### 6. Intel oneAPI toolkit (needed for SYCL/ESIMD kernels: `icpx`, `oneDNN`, `tbb`; no `ocloc`, see step 4)

The offline installer is about 2.2 GB. Pick a scratch directory with enough free space (`.laiath/tmp`, or a big volume; `df -h <dir>`).
The `$HOME/.cache/laiath-setup` scratch below is a bootstrap-only exception to the canonical temp rule (`.claude/rules/environment-and-shell.md`, "Temp & scratch (canonical rule)"): it runs before a checkout `.venv` exists.
If `no_proxy` lists the download host, clear it for the download (`no_proxy= NO_PROXY= wget ...`).

```bash
SCRATCH="$HOME/.cache/laiath-setup"          # or a big volume
mkdir -p "$SCRATCH/oneapi-dl" "$SCRATCH/oneapi-extract"

# 1. In a browser open the official page and choose Linux > Offline installer, release 2026.1.0
#    (the only validated version; the page defaults to the newest release, so pick 2026.1.0 from its version list):
#    https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html
#    Save the .sh file into "$SCRATCH/oneapi-dl" (or copy the link it shows and wget it there).
INSTALLER="$(ls -t "$SCRATCH"/oneapi-dl/*.sh | head -n 1)"
sh "$INSTALLER" -x -f "$SCRATCH/oneapi-extract" --log "$SCRATCH/oneapi-extract.log"

# User-mode install. --eula=accept accepts the Intel licence: read it first, only you can accept it.
"$(ls -d "$SCRATCH"/oneapi-extract/*/ | head -n 1)bootstrapper" -s --action install --eula=accept \
  --install-dir "$HOME/intel/oneapi" \
  --components intel.oneapi.lin.dpcpp-cpp-compiler:intel.oneapi.lin.dnnl:intel.oneapi.lin.tbb.devel \
  --log-dir "$SCRATCH/oneapi-logs"

# check (new shell): icpx 2026.1.0; ocloc comes from /usr/bin (step 4), not from oneAPI
. "$HOME/intel/oneapi/setvars.sh" >/dev/null 2>&1 && icpx --version | head -n 1
command -v ocloc
```

### 7. Model directory

```bash
SCRATCH="$HOME/.cache/laiath-setup"
mkdir -p "$SCRATCH/models"          # empty until you place GGUF models in it
```

### 8. Shell environment file

Create `~/.config/laiath/env.sh` yourself (no secrets), then `source` it from `~/.bashrc`:

```bash
SCRATCH="$HOME/.cache/laiath-setup"
mkdir -p "$HOME/.config/laiath"
cat > "$HOME/.config/laiath/env.sh" <<EOF
export LAIATH_MODEL_DIR="\${LAIATH_MODEL_DIR:-$SCRATCH/models}"
[ -f "\$HOME/.cargo/env" ] && . "\$HOME/.cargo/env"
[ -f "\$HOME/intel/oneapi/setvars.sh" ] && . "\$HOME/intel/oneapi/setvars.sh" >/dev/null 2>&1
EOF
echo '[ -f "$HOME/.config/laiath/env.sh" ] && . "$HOME/.config/laiath/env.sh"' >> ~/.bashrc
. "$HOME/.config/laiath/env.sh"
```

### 9. Verify

```bash
python3 .laiath/scripts/host_ready.py          # full machine readiness (toolchains, oneAPI, GPU, groups, dirs)
sycl-ls                                        # lists the Intel GPU
cd laiath && cargo check -p laiath-api && cd ..
```

Start a new Claude Code session afterwards: no `<preflight-check>` block appears (the hook omits it when nothing is missing).

---

## 🪟 Windows install steps

Run repo-relative commands from the repository root in **CMD** (PowerShell variants are marked).

### 1. Git and Python 3.10+ (required)

1. Install **Git for Windows** from <https://git-scm.com/download/win>.
2. Install the **latest stable Python 3** (3.10 or newer) from <https://www.python.org/downloads/windows/> and tick **"Add python.exe to PATH"**.
3. Disable the Microsoft Store aliases: Settings → *Apps* → *Advanced app settings* → *App execution aliases* →
   switch **OFF** `App Installer: python.exe` and `App Installer: python3.exe`.

```cmd
git --version
py -3 --version
python --version
```

### 2. Git submodule (optional)

The only submodule is `skills/profiling/vtune-lite` (the profiling skill, `https://github.com/intel/vtune-lite.git`, declared in `.gitmodules`). Fetch it with `git submodule update --init skills/profiling/vtune-lite` only if you profile. llguidance/toktrie come from crates.io (Cargo.toml), not from a submodule.

### 3. Python virtual environment and harness packages (required)

```cmd
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-harness.txt
:: requirements-harness.txt: pyyaml, jsonschema, pytest, requests, pypdf
:: check
.venv\Scripts\python.exe -c "import yaml, jsonschema, pytest, requests, pypdf; print('OK')"
```

Behind a proxy, set `HTTP_PROXY` / `HTTPS_PROXY` first; outside that network unset them.

Start Claude Code from a shell with the venv active (`.venv\Scripts\activate.bat`, or put `.venv\Scripts` first on `PATH`) so hooks that launch `python` use it; otherwise run harness commands as `.venv\Scripts\python.exe`.

### 4. Rust (needed to build laiath)

The compiler version is pinned by the repo in `laiath/rust-toolchain.toml` (currently `1.88.0`), so install that one, not the latest.

1. Download and run `rustup-init.exe` from <https://rustup.rs> (choose the *minimal* profile, default toolchain `1.88.0`;
   the MSVC target needs the Visual Studio Build Tools "Desktop development with C++" workload).
2. In a new shell:

```cmd
rustup toolchain install 1.88.0 --profile minimal --component rustfmt --component clippy
rustup default 1.88.0
:: check
cargo --version
```

Fetch the crates (downloads, can take several minutes):

```cmd
cd laiath
cargo fetch --locked
cd ..
```

### 5. Intel oneAPI toolkit (needed for SYCL/ESIMD kernels: `icpx`, `oneDNN`)

1. Download the **Intel oneAPI Base Toolkit 2026.1.0** (the only supported version; a newer or older release is not validated) from
   <https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html>
   (Windows, local installer; pick release 2026.1.0 from the version list). Read and accept the Intel licence in the installer yourself.
2. Select at least the **DPC++/C++ Compiler**, **oneDNN** and **oneTBB** components.
3. Make the compiler visible in each shell (use the version folder that exists on your machine):

```cmd
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
:: or only add the bin directories
set "PATH=C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin;%PATH%"
:: check
icpx --version
```

PowerShell users run `cmd /k "call setvars.bat"` or add the directories to the User `Path` in System Properties.

### 6. GPU driver (needed to run on an Intel GPU)

Install the current **Intel Arc / Intel Graphics driver** from <https://www.intel.com/content/www/us/en/download-center/home.html>
(or via Windows Update / OEM). Check with `sycl-ls` (from the oneAPI shell) that the GPU is listed.

### 7. Model directory

```cmd
mkdir %USERPROFILE%\.cache\laiath-setup\models
setx LAIATH_MODEL_DIR "%USERPROFILE%\.cache\laiath-setup\models"
```

`setx` takes effect in new shells only.

### 8. Git Bash note

Git Bash's `/usr/bin/find` can shadow Windows `find.exe`. A `.bat` file that pipes into `find` must call
`%SystemRoot%\System32\find.exe` by full path.

### 9. Verify

```cmd
.venv\Scripts\python.exe .laiath\scripts\host_ready.py
cd laiath && cargo check -p laiath-api && cd ..
```

Start a new Claude Code session afterwards: no `<preflight-check>` block appears (the hook omits it when nothing is missing).

---

## 🔍 Pre-Flight Verification

The build box is never a fixed value: when the prompt does not name it and `LAIATH_GPU_EXEC` is unset, the agent asks you (`local`, `remote:<ref>`, or the box your prompt names).

### Workloads tree

LAIATH `workloads/` holds LAIATH's own fixtures and the perf-sweep chain; the LAIATH harness needs nothing else.

### Install policy
Agents and hooks install nothing. When the `<preflight-check>` block starts with `STOP`, the agent shows you the missing items and the guide and waits for you to install; in a headless run (`LAIATH_HEADLESS_GOAL=1`) nobody can install, so the agent runs `tools/setup/bootstrap_env.sh --approved` (Windows `.bat`) itself, continues the task and copies the script's install report into its final report; it ends the run early only when the script fails or a system install (`[ask]`) is needed. What a headless run installs, and how to start one: [`HEADLESS_RUN.md`](HEADLESS_RUN.md).

### Automatic check at session start
At every Claude Code session start (startup, clear, compact) the registered hook `.claude/hooks/session-start.py` writes a `<preflight-check>` block into the session context. It runs the project interpreter (`.venv` when present, else the hook's own Python) as a subprocess and checks: Python 3.10 or newer, `pyyaml`, `jsonschema`, `pytest`, and `cargo` on PATH.

- Missing Python version, `pyyaml`, `jsonschema` or the submodule: the block starts with `STOP` and instructs the agent not to start task work until the gaps are closed. Each gap is marked `[manual]` (you install it by hand from the install guide, for example the submodule fetch or the pip packages; the agent runs no install command) or `[ask]` (it needs a credential, secret, resource access or your authorization, for example installing a newer Python); the agent shows you the missing items, the guide and the `[ask]` gaps. This is an instruction to the agent. A start-up hook cannot block the session itself, so the stop is not enforced by the program.
- Missing `pytest`: a warning, work may continue.
- Missing `cargo` (or `icpx`): a `[box]` line, never a start blocker (nothing here installs the toolchain; see the install guide). It matters only when the task builds or runs on this machine; then a build box named by the request or `LAIATH_GPU_EXEC` provides it.
- `grep` is probably a wrapper (`ugrep` on PATH, or a `grep` function or alias in a bash start-up file): the block `<grep-note>` says an empty `grep` result is not proof of absence; use `git grep -n` or `.venv/bin/python -I`.
- Reading a PDF (paper-only tasks): `pypdf` is in `requirements-harness.txt`; extract text with `.venv/bin/python -I` (`pypdf.PdfReader`), because `Read` needs `pdftoppm`. `model_intake.py <arxiv url> --task-dir <d>` does the fetch, the text and the HF/GitHub link list (`paper-intake.json`).
- The check itself failing (timeout, interpreter not runnable): the block says `unchecked`; the session starts normally.

### Run the diagnostic by hand
These scripts are not registered as hooks; run them yourself when you want the same checks on the command line (plus a proxy reachability warning):
- **Linux:**
  ```bash
  .claude/hooks/preflight.sh
  ```
- **Windows:**
  ```cmd
  .claude\hooks\preflight.bat
  ```

If a required item is missing the script prints a `[LAIATH PRE-FLIGHT ERROR]` banner and exits 1.

### Full machine readiness
`python3 .laiath/scripts/host_ready.py` is the complete readiness check (toolchain pins, `icpx`, and more). Run it before a first build. `python3 .laiath/scripts/hook_launcher_rewrite.py --host` checks that `python` is on PATH the way hooks launch it.

### Verify Hardware Visibility:
```bash
sycl-ls
```
Expected output should list your Intel Arc GPU (e.g. `[opencl:gpu]` or `[ext_oneapi_level_zero:gpu]`).

### Verify Engine Build:
```bash
cd laiath
cargo check -p laiath-api
```

---

## 🛠️ Common Pitfalls & Troubleshooting

### 1. `python: command not found` on Linux
- **Cause:** Debian/Ubuntu distros often do not include `/usr/bin/python` by default.
- **Fix:** create the venv (Linux step 2) and put `.venv/bin` first on `PATH` before starting Claude Code; no system `python` alias is needed.

### 2. `cargo build` cannot fetch `llguidance`
- **Cause:** llguidance/toktrie come from crates.io (Cargo.toml), not from a submodule. The crates registry is unreachable (proxy) or `cargo fetch --locked` has not run.
- **Fix:** Export the proxy and run `cargo fetch --locked` in `laiath/`.

### 3. Proxy timeouts
- **Cause:** `HTTP_PROXY` or `HTTPS_PROXY` points to a proxy that is not reachable from your current network (for example a corporate proxy while working outside that network).
- **Fix:** Unset both variables outside that network. `.claude/hooks/preflight.sh` warns when a configured proxy does not answer. `.harness/scripts/research_cycle.py` reads `LAIATH_RESEARCH_PROXY`, then the standard proxy variables, and connects directly when none is set.

### 4. `ModuleNotFoundError: No module named 'yaml'`
- **Cause:** The Python interpreter running the hook does not have `pyyaml` installed.
- **Fix:** Activate your workspace virtual environment (`source .venv/bin/activate` or `.\.venv\Scripts\activate`) or install the packages as in the install steps (Linux step 2, Windows step 3).
