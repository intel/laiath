---
description: "Clean-rebuild runbook for laiath-engine and laiath-api with SYCL/HTTP features and ship-list verification."
---

# LAIATH API Build Runbook

Operational entry point for producing a runnable `laiath-api` HTTP server
bundle (OpenAI Chat Completions + Anthropic Messages, both always-on). This
skill exists because prior builds repeatedly produced `.exe`/`.dll` artifacts
that compiled cleanly but **failed at HTTP request time** — the root cause is
always one of three footguns documented below.

**Slash command**: `/laiath:build-laiath-api [--debug] [--ship-dir <path>] [--verify-only] [--smoke]`

---

## The three footguns (read before building)

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | `laiath-api.exe` runs, immediately prints `laiath-api: real server requires --features sycl,http` and exits with code 1 | Built without the SYCL + HTTP cargo features — `default = []` in Cargo.toml so `cargo build -p laiath-api --release` alone compiles a stub `main()` that exits. See `crates/laiath-api/src/bin/laiath-api.rs:7-13` and `crates/laiath-api/Cargo.toml:8-26`. | Always pass `--features sycl,http`. |
| 2 | Server starts, then fails with `engine DLL load failed` / `no engines found` / `ambiguous engines` | The api exe never builds the engine cdylib itself — it dynamically loads `laiath_engine.dll` at startup via `abi_stable::RootModule::load_from_file`. Resolution order is documented in `engines.toml` header and `crates/laiath-api/src/engine_loader.rs:113-145`. | Build `laiath-engine` separately (Step 1 below). `laiath-api/build.rs:1-27` copies `engines.toml` to the target dir; `laiath_engine.dll` must land there too. |
| 3 | Cargo fails partway through `laiath-kernels` build with `icpx: not found` or SYCL header missing | `crates/laiath-kernels/build.rs` spawns `icpx` as a subprocess to compile the SYCL .cpp sources. If oneAPI is not on `PATH` *at cargo-invocation time*, the build fails (or worse, silently skips DLL compile in some configurations). | `export PATH` to include the oneAPI compiler bin **before** running `cargo build`. See Step 0. |
| 4 | A debug variable (dump, trace, fault switch) has no effect, or startup prints a warning `... the diagnostics feature is off in <sides>; it is ignored there` | Debug-only environment reads are compiled out unless the `diagnostics` feature is on; `curl /version` shows `"diagnostics": false`, and `diagnostics_api` / `diagnostics_engine` tell which build lacks it. | Rebuild both crates (`laiath-engine` and `laiath-api`) with `diagnostics`. |

The dev build turns on the `diagnostics` feature; `curl /version` shows `"diagnostics": true|false`. Row 4 above covers a debug variable that has no effect.

**Ship build:** drop `diagnostics` for any binary that leaves the dev box (the `--ship-dir` step and the reference's ship list), because debug-only environment reads are compiled out of shipped builds.

A fourth, quieter footgun: if you ship the exe to a fresh machine without the
Intel runtime DLLs (`sycl.dll`, `ze_loader.dll`, `dnnl.dll`, etc.) on `PATH`,
the exe loads `laiath_engine.dll` successfully, accepts an HTTP request, then
crashes on the first GPU kernel dispatch. See `.claude/commands/laiath/references/build-laiath-api-reference.md`.

On Linux, a source build needs these before Step 0: the apt packages `build-essential cmake pkg-config git git-lfs`, the Intel GPU compute runtime, the oneAPI components (`icpx`, oneDNN, `ocloc`), the Rust toolchain from `laiath/rust-toolchain.toml` (`rustup toolchain install 1.88.0 --component rustfmt --component clippy`) (llguidance/toktrie come from crates.io (Cargo.toml); no submodule). Install them by hand per `docs/setup/PREFLIGHT_GUIDE.md`. If a package is missing and no root access exists, report that to the orchestrator and stop.

---

## Build policy: ALWAYS CLEAN REBUILD (full `cargo clean`)

This skill **always performs a full workspace `cargo clean`** before any build:

- `laiath-engine` statically links `laiath-kernels`, and `laiath-kernels/build.rs` shells out to `icpx` to compile SYCL `.cpp` → `laiath_kernels.dll`. Cargo's fingerprinting does not track C++ edits/flags reliably; a stale DLL drifts from Rust FFI and crashes on first dispatch.
- `laiath-api` loads `laiath_engine.dll` via `abi_stable` at startup; an ABI minor-version mismatch against a stale cdylib fails at `RootModule::load_from_file`.
- **Unqualified `cargo clean` is required** — `cargo clean -p` leaves per-feature-set hash dirs under `target/<profile>/build/laiath-kernels-<hash>/`, skipping `build.rs`.
- **Separate target dir for task builds** — task builds export `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`. Give task builds their own `CARGO_TARGET_DIR` so profile switches do not rebuild shared trees. Step 0 prints `BUILD-PROFILE-NOTE` when `.laiath-build-profile` changes.

If iterating on non-SYCL Rust code incrementally, invoke `cargo` directly rather than this skill.

---

## Required context `[AI]`

Read these env vars (set defaults if missing):

- `LAIATH_ONEAPI_BIN` — oneAPI compiler bin dir (`icpx` + SYCL runtime). Windows default: `/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin`.
- `LAIATH_ONEAPI_REDIST` — oneAPI redistributable bin (`dnnl.dll`, etc.). Windows default: `/c/Program Files (x86)/Intel/oneAPI/2026.1/bin`.
- `LAIATH_OCLOC_BIN` — optional ocloc bin dir. Windows default: `/c/Program Files (x86)/Intel/oneAPI/ocloc/latest/bin`.
  On Linux, source `$ONEAPI_ROOT/setvars.sh` first, then set all three to an existing directory (e.g. `dirname "$(command -v icpx)"`) so Step 0 never adds an empty `PATH` entry.
- `LAIATH_WS` — workspace root (`${LAIATH_WS:-$(git rev-parse --show-toplevel)/laiath}` — resolve from the current repo, never a hardcoded sibling checkout).
- `DNNL_ROOT` — optional oneDNN override; **leave unset for default builds** (`build.rs` resolves from active oneAPI automatically).
- Linux GPU userspace: Intel compute runtime packages and `render,video` group membership (`sg render -c '<cmd>'` if added mid-session).
- `LAIATH_CRATES_PROXY` — HTTP proxy for cargo crate downloads after `cargo clean` (default: your `https_proxy` when set, i.e. your corporate proxy; applied only if `HTTP_PROXY`/`HTTPS_PROXY` are unset; set `LAIATH_CRATES_PROXY=` to disable on direct-internet boxes).

Slash-command args: `--debug` (debug profile), `--ship-dir <path>` (stage ship artifacts), `--verify-only` (skip clean+build, run Step 3), `--smoke` (boot on `127.0.0.1:8080`, hit `/v1/models`, shut down).
Derived constants: `PROFILE` = `release` (unless `--debug`), `FEATURES` = `sycl,http,diagnostics` (dev build; drop `diagnostics` for a ship build, see "Ship build"), `TARGET_DIR` = `$LAIATH_WS/target/$PROFILE`.

---

## Step 0 — Environment + clean `[AI]`

```bash
export BUILD_START=$(date +%s)
echo "BUILD_START=$BUILD_START ($(date '+%Y-%m-%d %H:%M:%S'))"

export PATH="$LAIATH_ONEAPI_BIN:$LAIATH_ONEAPI_REDIST:$LAIATH_OCLOC_BIN:$PATH"
export CARGO_PROFILE_RELEASE_DEBUG=line-tables-only

export LAIATH_CRATES_PROXY="${LAIATH_CRATES_PROXY-${https_proxy:-}}"
if [ -n "$LAIATH_CRATES_PROXY" ]; then
    export HTTP_PROXY="${HTTP_PROXY:-$LAIATH_CRATES_PROXY}"
    export HTTPS_PROXY="${HTTPS_PROXY:-$LAIATH_CRATES_PROXY}"
    echo "[build] cargo crate-download proxy: $HTTP_PROXY"
fi

command -v icpx       || { echo "FAIL: icpx not on PATH; check LAIATH_ONEAPI_BIN"; exit 1; }
command -v cargo      || { echo "FAIL: cargo not on PATH"; exit 1; }

cd "$LAIATH_WS"
git lfs pull || echo "WARN: git lfs pull failed — LFS files may be pointer stubs"

STAMP="${CARGO_TARGET_DIR:-$LAIATH_WS/target}/.laiath-build-profile"
PREV=$(cat "$STAMP" 2>/dev/null || echo none)
[ "$PREV" = line-tables-only ] || echo "[build] BUILD-PROFILE-NOTE target=${CARGO_TARGET_DIR:-$LAIATH_WS/target} previous=$PREV now=line-tables-only"

cargo clean
mkdir -p "$(dirname "$STAMP")" && echo line-tables-only > "$STAMP"
```

If `--verify-only`, skip `cargo clean` and jump straight to **Step 3**.

---

## Step 1 — Build the engine cdylib `[AI]`

```bash
cargo build -p laiath-engine --features sycl,diagnostics ${PROFILE:+--release}
```

**Verify**: `target/$PROFILE/laiath_engine.dll`, `laiath_kernels.dll`, and `laiath_kernels_lgrf.dll` exist with mtime newer than `BUILD_START`.

---

## Step 2 — Build the api exe `[AI]`

```bash
cargo build -p laiath-api --features "$FEATURES" ${PROFILE:+--release}
```

Produces `laiath-api.exe`, `laiath_kernels.dll`, `laiath_kernels_lgrf.dll`, and `engines.toml` in `target/$PROFILE/` alongside `laiath_engine.dll` from Step 1.

---

## Step 3 — Verify the ship list `[AI]`

```bash
cd "$LAIATH_WS"
TARGET_DIR="target/${PROFILE:-release}"
START_TS=${BUILD_START:-0}

errors=0
for f in laiath-api.exe laiath_engine.dll laiath_kernels.dll laiath_kernels_lgrf.dll; do
    if [ -f "$TARGET_DIR/$f" ]; then
        size=$(stat -c %s "$TARGET_DIR/$f" 2>/dev/null || stat -f %z "$TARGET_DIR/$f")
        mtime=$(stat -c %Y "$TARGET_DIR/$f" 2>/dev/null || stat -f %m "$TARGET_DIR/$f")
        if [ "$START_TS" -gt 0 ] && [ "$mtime" -lt "$START_TS" ]; then
            printf "  STALE %-29s %10s bytes  (older than BUILD_START — clean did not work)\n" "$f" "$size"
            errors=$((errors+1))
        else
            printf "  OK    %-29s %10s bytes\n" "$f" "$size"
        fi
    else
        if [ "$f" = "laiath_kernels_lgrf.dll" ]; then
            echo "  WARN  $f missing — Q4_0 inference will fail at first kernel dispatch"
        else
            printf "  MISS  %-29s\n" "$f"
            errors=$((errors+1))
        fi
    fi
done

for f in engines.toml dnnl.dll; do
    if [ -f "$TARGET_DIR/$f" ]; then
        size=$(stat -c %s "$TARGET_DIR/$f" 2>/dev/null)
        printf "  OK    %-29s %10s bytes  (mtime preserved from source)\n" "$f" "$size"
    else
        printf "  MISS  %-29s\n" "$f"
        errors=$((errors+1))
    fi
done

[ $errors -eq 0 ] || { echo "FAILED: $errors required artifact(s) missing"; exit 1; }
echo "ship-list OK"
```

---

## Optional Stage/Smoke Steps, Ship List & CLI Reference

For **Step 4** (`--ship-dir`), **Step 5** (`--smoke`), the deployment **Ship list**, **cargo features**, and **server CLI** reference, read `.claude/commands/laiath/references/build-laiath-api-reference.md`.

---

## Default invocation (copy-paste)

```bash
export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
export CARGO_PROFILE_RELEASE_DEBUG=line-tables-only
cargo clean
cargo build -p laiath-engine --features sycl,diagnostics --release
cargo build -p laiath-api    --features sycl,http,diagnostics --release
ls -la target/release/{laiath-api.exe,laiath_engine.dll,laiath_kernels.dll,laiath_kernels_lgrf.dll,engines.toml,dnnl.dll}
```
