#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# tools/setup/bootstrap_env.sh — the one script for LAIATH environment setup on Linux. Every setup command lives here;
# an agent never runs apt, usermod, rustup, wget or an installer by hand (Claude Code auto mode blocks those).
# Steps: .venv + requirements-harness.txt, ~/.local/bin/python link,
#   apt packages (core + Intel GPU runtime), render/video group, rustup + Rust 1.88.0, cargo fetch --locked,
#   oneAPI offline installer (download, extract, silent user-mode install with --eula accept),
#   and ${HOME}/.config/laiath/env.sh with LAIATH_MODEL_DIR / cargo / oneAPI.
# Each step is skipped when it is already satisfied. Prerequisites: git, curl, Python 3.10+ (without python3-venv the
# .venv is made --without-pip and pip comes from the host pip or from get-pip.py).
#
# Install permission gate: nothing changes until the user approved the printed list (that approval also covers the
# oneAPI licence acceptance and the sudo steps):
#   ./tools/setup/bootstrap_env.sh --plan                print the list, change nothing (exit 0)
#   ./tools/setup/bootstrap_env.sh                       terminal: show the list, ask y/N; no terminal: print it, exit 10
#   ./tools/setup/bootstrap_env.sh --approved            run after the user said yes (or LAIATH_INSTALL_APPROVED=1)
#   ./tools/setup/bootstrap_env.sh --approved --sudo-stdin   read the sudo password from stdin (one line) for `sudo -S`
# Sudo: steps that need root run `sudo -S -p ''`. The password comes only from --sudo-stdin or a hidden terminal prompt
# (read -s); it is held in one shell variable, never exported, echoed or written to a file. Passwordless sudo is used
# when it exists. With no way to get a password the script exits 11 before changing anything.
# Who runs it: in an interactive session the user runs it by hand (docs/setup/PREFLIGHT_GUIDE.md); an agent does not.
# A headless run (LAIATH_HEADLESS_GOAL=1) has no user, so the agent runs it with --approved itself (CLAUDE.md,
# Pre-flight bullet). Headless never runs the sudo steps (apt, usermod): they are listed as skipped in the report.
# Install report: every step is recorded as installed, present, skipped or failed; the report is printed at the end
# (also when a step fails) and written to ${LAIATH_SCRATCH_DIR:-~/.cache/laiath-setup}/bootstrap-report.txt, so the
# agent can name every install in its final report.
# Environment overrides: LAIATH_SCRATCH_DIR (default ~/.cache/laiath-setup; point it at a big
# volume when the home disk is small), LAIATH_ONEAPI_URL, LAIATH_ONEAPI_INSTALL_DIR.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "=== [LAIATH] Starting Linux Environment Bootstrap ==="
cd "${REPO_ROOT}"

# Install permission gate (see the header): list everything that would be installed, then require approval.
APPROVED="${LAIATH_INSTALL_APPROVED:-}"
PLAN_ONLY=""
SUDO_STDIN=""
for arg in "$@"; do
    case "${arg}" in
        --approved) APPROVED=1 ;;
        --plan) PLAN_ONLY=1 ;;
        --sudo-stdin) SUDO_STDIN=1 ;;
        *) echo "ERROR: unknown argument '${arg}' (use --plan, --approved or --sudo-stdin)." >&2; exit 2 ;;
    esac
done
SCRATCH="${LAIATH_SCRATCH_DIR:-${HOME}/.cache/laiath-setup}"
# NOTE: project standard is oneAPI 2026.1; this default is the 2026.2.0.667 offline toolkit (no 2026.1
# installer URL is recorded in the repo). Set LAIATH_ONEAPI_URL to the 2026.1 offline installer to pin it.
ONEAPI_URL="${LAIATH_ONEAPI_URL:-https://registrationcenter-download.intel.com/akdlm/IRC_NAS/902d3dfc-ece4-4282-9a4a-48020ca454e6/intel-oneapi-toolkit-2026.2.0.667_offline.sh}"
ONEAPI_DIR="${LAIATH_ONEAPI_INSTALL_DIR:-${HOME}/intel/oneapi}"
ONEAPI_COMPONENTS="intel.oneapi.lin.dpcpp-cpp-compiler:intel.oneapi.lin.dnnl:intel.oneapi.lin.tbb.devel"
ENV_FILE="${HOME}/.config/laiath/env.sh"
APT_PKGS="git cmake ninja-build python3 python3-venv python3-pip python-is-python3 curl wget intel-opencl-icd libze-intel-gpu1 libze1 libze-dev intel-ocloc clinfo gh"

need_apt() { command -v dpkg >/dev/null 2>&1 && for p in ${APT_PKGS}; do dpkg -s "${p}" >/dev/null 2>&1 || return 0; done; return 1; }
need_groups() { local g; g="$(id -nG)"; [[ " ${g} " == *" render "* && " ${g} " == *" video "* ]] && return 1; return 0; }
# rustup on PATH counts too: an image may keep Rust outside ~/.cargo (RUSTUP_HOME/CARGO_HOME under /opt).
rustup_bin() { command -v rustup 2>/dev/null || echo "${HOME}/.cargo/bin/rustup"; }
need_rust() { ! { command -v cargo >/dev/null 2>&1 || [[ -x "${HOME}/.cargo/bin/cargo" ]]; } || ! { [[ -x "$(rustup_bin)" ]] && "$(rustup_bin)" toolchain list 2>/dev/null | grep -q '^1\.88\.0'; }; }
need_oneapi() { ! command -v icpx >/dev/null 2>&1 && [[ ! -f "${ONEAPI_DIR}/setvars.sh" && ! -f "/opt/intel/oneapi/setvars.sh" ]]; }
HEADLESS=""; [[ "${LAIATH_HEADLESS_GOAL:-}" == "1" ]] && HEADLESS=1
# Headless never runs a sudo step: no password can be typed, and a system change in a shared box or image is not ours.
need_sudo() { [[ -z "${HEADLESS}" ]] && { need_apt || need_groups; }; }

# Install report: one line per step, printed at exit (also on failure) and written to REPORT_FILE.
REPORT=()
STEP="start"
report() { REPORT+=("$1"); }
REPORT_FILE="${SCRATCH}/bootstrap-report.txt"
print_report() {
    local rc=$? l
    [[ ${rc} -ne 0 ]] && REPORT+=("failed: step '${STEP}' (exit ${rc}); the steps after it did not run")
    {
        echo "=== [LAIATH] Install report ($(date -u +%Y-%m-%dT%H:%M:%SZ), exit ${rc}${HEADLESS:+, headless}) ==="
        for l in "${REPORT[@]}"; do echo "  - ${l}"; done
    } | tee "${REPORT_FILE}" || true
    echo "Install report written to ${REPORT_FILE}"
}

echo "Install plan (nothing is changed until it is approved):"
[[ -x ".venv/bin/python" ]] && echo "  - keep the existing .venv" || echo "  - create the virtual environment ${REPO_ROOT}/.venv"
echo "  - pip install --upgrade pip, then every package of requirements-harness.txt into .venv:"
grep -vE '^[[:space:]]*(#|$)' requirements-harness.txt | sed 's/^/      /'
command -v python >/dev/null 2>&1 || echo "  - create the link ~/.local/bin/python -> python3"
if need_apt; then echo "  - SUDO: apt-get update, apt-get install -y ${APT_PKGS}"; else echo "  - apt packages are present (no sudo)"; fi
if need_groups; then echo "  - SUDO: usermod -a -G render,video ${USER:-$(id -un)} (log out and in afterwards)"; else echo "  - render/video group membership present"; fi
if need_rust; then echo "  - download rustup (https://sh.rustup.rs) and install Rust 1.88.0 (minimal profile) into ~/.cargo"; else echo "  - Rust 1.88.0 toolchain is present"; fi
echo "  - cargo fetch --locked in laiath/ (downloads crates, up to 15 min, output filtered)"
if need_oneapi; then
    echo "  - download the Intel oneAPI offline installer (about 2.2 GB) into ${SCRATCH}/oneapi-dl, with no_proxy cleared:"
    echo "      ${ONEAPI_URL}"
    echo "  - extract it and install in user mode into ${ONEAPI_DIR} with --eula accept (this approval accepts the Intel licence)"
    echo "      components: ${ONEAPI_COMPONENTS}"
else echo "  - Intel oneAPI is present (no download)"; fi
echo "  - create ${SCRATCH}/models and write ${ENV_FILE} (exports LAIATH_MODEL_DIR, cargo and oneAPI paths; no secrets)"
if need_sudo; then echo "  - sudo password: pass --sudo-stdin (one line on stdin) or type it at the hidden prompt; it is never stored"; fi
if [[ -n "${HEADLESS}" ]] && { need_apt || need_groups; }; then echo "  - headless: the SUDO steps above are skipped and listed in the install report"; fi
if [[ -n "${PLAN_ONLY}" ]]; then
    exit 0
fi
if [[ -z "${APPROVED}" ]]; then
    if [[ -t 0 ]]; then
        read -r -p "Install the items above? [y/N] " answer
        [[ "${answer}" == "y" || "${answer}" == "Y" ]] || { echo "Not approved; nothing was installed." >&2; exit 10; }
    else
        echo "APPROVAL NEEDED: nothing was installed. Get the user's permission for the list above, then run with --approved." >&2
        exit 10
    fi
fi

mkdir -p "${SCRATCH}"
trap print_report EXIT

# Sudo password first (only when a sudo step is pending), so a missing password stops the run before any change. Held in SUDO_PW, never exported or written to a file.
SUDO_PW=""
if need_sudo && ! sudo -n true 2>/dev/null; then
    if [[ -n "${SUDO_STDIN}" ]]; then
        IFS= read -r SUDO_PW || true
    elif { : < /dev/tty; } 2>/dev/null; then
        IFS= read -rs -p "[sudo] password for $(id -un): " SUDO_PW < /dev/tty || true; echo
    fi
    if [[ -z "${SUDO_PW}" ]]; then
        echo "SUDO PASSWORD NEEDED: nothing was changed. Run again with --approved --sudo-stdin (password on stdin) or on a terminal." >&2
        exit 11
    fi
    if ! printf '%s\n' "${SUDO_PW}" | sudo -S -p '' true 2>/dev/null; then echo "ERROR: sudo rejected the password." >&2; exit 11; fi
fi
run_sudo() { if [[ -n "${SUDO_PW}" ]]; then printf '%s\n' "${SUDO_PW}" | sudo -S -p '' "$@"; else sudo -n "$@"; fi; }

# 0. Prerequisites the script itself needs
for tool in git; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "ERROR: '${tool}' not found on PATH. Install it first (e.g. 'sudo apt install ${tool}')." >&2
        exit 1
    fi
done

# 1. Discover host Python 3
HOST_PYTHON=""
if command -v python3 >/dev/null 2>&1; then
    HOST_PYTHON="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    HOST_PYTHON="$(command -v python)"
fi

if [[ -z "${HOST_PYTHON}" ]]; then
    echo "ERROR: No Python 3 interpreter found on PATH." >&2
    echo "Please install Python 3.10+ (e.g. 'sudo apt install python3 python3-venv python3-pip')." >&2
    exit 1
fi

PY_VER="$(${HOST_PYTHON} -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Found host Python: ${HOST_PYTHON} (version ${PY_VER})"

# Ensure 'python' is resolvable on PATH (satisfies Claude Code exec hook prerequisite)
if ! command -v python >/dev/null 2>&1; then
    echo "Creating user symlink ~/.local/bin/python -> ${HOST_PYTHON}..."
    mkdir -p "${HOME}/.local/bin"
    ln -sf "${HOST_PYTHON}" "${HOME}/.local/bin/python"
    export PATH="${HOME}/.local/bin:${PATH}"
    report "installed: symlink ${HOME}/.local/bin/python -> ${HOST_PYTHON}"
fi

# 2. (no submodule step: llguidance/toktrie come from crates.io, see laiath/Cargo.toml)

# 3. Create / Verify Workspace Virtual Environment (.venv)
# --system-site-packages: packages the host or image already ships (torch, transformers, ...) stay visible in .venv.
# Without python3-venv (no ensurepip, e.g. the intel/oneapi-toolkit images) the venv is made --without-pip and the
# host pip installs into it (pip --python), so no system package is needed.
STEP="venv"
VENV_PYTHON="${REPO_ROOT}/.venv/bin/python"
PIP=("${VENV_PYTHON}" -m pip)
if [[ ! -x ".venv/bin/python" ]] || ! "${VENV_PYTHON}" -c 'import sys' >/dev/null 2>&1; then
    echo "Creating virtual environment at ${REPO_ROOT}/.venv..."
    if ${HOST_PYTHON} -m venv --system-site-packages --clear .venv; then
        report "installed: virtual environment ${REPO_ROOT}/.venv (--system-site-packages, ${HOST_PYTHON} ${PY_VER})"
    elif ${HOST_PYTHON} -m pip --version >/dev/null 2>&1; then
        echo "  ensurepip is missing (no python3-venv): creating .venv --without-pip; the host pip installs into it."
        ${HOST_PYTHON} -m venv --system-site-packages --without-pip --clear .venv
        report "installed: virtual environment ${REPO_ROOT}/.venv (--system-site-packages --without-pip: no python3-venv on the host; host pip installs into it)"
    else
        echo "  ensurepip and host pip are both missing: creating .venv --without-pip and bootstrapping pip from https://bootstrap.pypa.io/get-pip.py."
        ${HOST_PYTHON} -m venv --system-site-packages --without-pip --clear .venv
        curl -fsSL --retry 3 https://bootstrap.pypa.io/get-pip.py -o "${SCRATCH}/get-pip.py"
        "${VENV_PYTHON}" "${SCRATCH}/get-pip.py" --quiet
        report "installed: virtual environment ${REPO_ROOT}/.venv (--system-site-packages --without-pip: no python3-venv and no host pip)"
        report "installed: pip into .venv from https://bootstrap.pypa.io/get-pip.py"
    fi
else
    report "present: virtual environment ${REPO_ROOT}/.venv"
fi
"${PIP[@]}" --version >/dev/null 2>&1 || PIP=(${HOST_PYTHON} -m pip --python "${VENV_PYTHON}")

STEP="pip"
echo "Upgrading pip and installing requirements-harness.txt..."
PIP_BEFORE="$("${PIP[@]}" freeze --local 2>/dev/null | sort)"
if [[ "${PIP[*]}" == "${VENV_PYTHON} -m pip" ]]; then "${PIP[@]}" install --upgrade pip --quiet; fi
"${PIP[@]}" install -r requirements-harness.txt --quiet
PIP_NEW="$(comm -13 <(printf '%s\n' "${PIP_BEFORE}") <("${PIP[@]}" freeze --local 2>/dev/null | sort) | tr '\n' ' ')"
if [[ -n "${PIP_NEW// /}" ]]; then report "installed into .venv (pip, requirements-harness.txt): ${PIP_NEW% }"; else report "present: requirements-harness.txt packages in .venv"; fi

# 5. System packages and GPU group (sudo; never headless)
STEP="system packages"
if [[ -n "${HEADLESS}" ]]; then
    if need_apt; then report "skipped (headless, needs sudo): apt-get install $(for q in ${APT_PKGS}; do dpkg -s "${q}" >/dev/null 2>&1 || printf '%s ' "${q}"; done)"; fi
    if need_groups; then report "skipped (headless, needs sudo): usermod -a -G render,video $(id -un)"; fi
elif need_apt; then
    echo "Installing apt packages..."
    run_sudo apt-get update 2>&1 | tail -n 3
    run_sudo apt-get install -y ${APT_PKGS} 2>&1 | tail -n 5
    report "installed (sudo apt-get): ${APT_PKGS}"
fi
if [[ -z "${HEADLESS}" ]] && need_groups; then
    echo "Adding $(id -un) to render,video (log out and in to take effect)..."
    run_sudo usermod -a -G render,video "$(id -un)"
    report "installed (sudo usermod): $(id -un) added to render,video"
    GROUPS_CHANGED=1
fi

# 6. Rust 1.88.0 (rustup, user mode)
STEP="rust"
if need_rust; then
    echo "Installing Rust 1.88.0 via rustup..."
    curl -sSf --proto '=https' --tlsv1.2 https://sh.rustup.rs -o "${SCRATCH}/rustup-init.sh"
    sh "${SCRATCH}/rustup-init.sh" -y --profile minimal --default-toolchain 1.88.0 2>&1 | tail -n 4
    report "installed: Rust 1.88.0 (rustup, minimal profile) into ${HOME}/.cargo"
else
    report "present: Rust 1.88.0 toolchain ($(command -v cargo || echo "${HOME}/.cargo/bin/cargo"))"
fi
[[ -f "${HOME}/.cargo/env" ]] && . "${HOME}/.cargo/env"

# 7. Crates (cargo fetch is slow: timeout, download lines filtered)
STEP="cargo fetch"
if command -v cargo >/dev/null 2>&1 && [[ -f laiath/Cargo.toml ]]; then
    echo "cargo fetch --locked (up to 15 min)..."
    if ( cd laiath && timeout 900 cargo fetch --locked 2>&1 | grep -v -E '^[[:space:]]+(Downloaded|Downloading|Updating)' | tail -n 8 ); then
        report "fetched: crates of laiath/Cargo.lock (cargo fetch --locked into ${CARGO_HOME:-${HOME}/.cargo})"
    else
        echo "  [WARN] cargo fetch did not finish; re-run this script (it resumes)."
        report "failed (warning only): cargo fetch --locked did not finish"
    fi
fi

# 8. Intel oneAPI offline installer (user mode). no_proxy is cleared: *.intel.com in no_proxy sends this public host direct, where it times out.
STEP="oneAPI"
if need_oneapi; then
    mkdir -p "${SCRATCH}/oneapi-dl" "${SCRATCH}/oneapi-extract"
    INSTALLER="${SCRATCH}/oneapi-dl/$(basename "${ONEAPI_URL}")"
    echo "Downloading the oneAPI installer (resumes a partial file)..."
    no_proxy= NO_PROXY= wget -q -c -T 30 -t 5 -P "${SCRATCH}/oneapi-dl" "${ONEAPI_URL}"
    sh "${INSTALLER}" -x -f "${SCRATCH}/oneapi-extract" --log "${SCRATCH}/oneapi-extract.log" 2>&1 | tail -n 2
    BOOT="$(ls -d "${SCRATCH}"/oneapi-extract/*/ | head -n 1)bootstrapper"
    echo "Installing oneAPI into ${ONEAPI_DIR} (licence accepted by the approval)..."
    "${BOOT}" -s --action install --eula=accept --install-dir "${ONEAPI_DIR}" --components "${ONEAPI_COMPONENTS}" \
        --log-dir "${SCRATCH}/oneapi-logs" 2>&1 | tail -n 4
    report "installed: Intel oneAPI (${ONEAPI_COMPONENTS}) into ${ONEAPI_DIR}, EULA accepted, from ${ONEAPI_URL}"
else
    report "present: Intel oneAPI ($(command -v icpx || echo "${ONEAPI_DIR}"))"
fi

# 9. Model dir, env file
STEP="model dir and env file"
mkdir -p "${SCRATCH}/models" "$(dirname "${ENV_FILE}")"
{
    echo "# written by tools/setup/bootstrap_env.sh; no secrets"
    echo "export LAIATH_MODEL_DIR=\"\${LAIATH_MODEL_DIR:-${SCRATCH}/models}\""
    echo '[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"'
    echo "[ -f \"${ONEAPI_DIR}/setvars.sh\" ] && . \"${ONEAPI_DIR}/setvars.sh\" >/dev/null 2>&1"
} > "${ENV_FILE}"
report "written: ${ENV_FILE} (LAIATH_MODEL_DIR, cargo and oneAPI paths; no secrets)"
STEP="verify"
echo "Wrote ${ENV_FILE}: run 'source ${ENV_FILE}' (add it to ~/.bashrc). LAIATH_MODEL_DIR is a directory, empty until a model is placed in it."

# 10. Toolchain verification
echo "Verifying compilers and toolchains..."
if command -v cargo >/dev/null 2>&1; then
    echo "  [OK] Rust toolchain: $(cargo --version)"
else
    echo "  [WARN] 'cargo' not on PATH: source ${ENV_FILE}"
fi
if command -v icpx >/dev/null 2>&1; then
    echo "  [OK] Intel oneAPI compiler: $(icpx --version | head -n 1)"
elif [[ -f "${ONEAPI_DIR}/setvars.sh" ]]; then
    echo "  [OK] oneAPI installed at ${ONEAPI_DIR}; run: source ${ENV_FILE}"
else
    echo "  [WARN] Intel oneAPI compiler ('icpx') not found."
fi

echo "=== [LAIATH] Bootstrap complete! ==="
echo "Virtual environment ready at: .venv (activate: source .venv/bin/activate)"
if [[ "${GROUPS_CHANGED:-0}" == 1 ]]; then
    echo "NEXT: the render,video group change applies to new logins only. Log out and in, or run each GPU command as: sg render -c '<command>'. Then run: python3 .laiath/scripts/host_ready.py check"
fi
