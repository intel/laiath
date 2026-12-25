# Temp and cache layout

Every temp, scratch and cache path the harness writes lives under `<checkout>/.laiath/` (gitignored) and is isolated per process, per session or per task, so two sessions or tasks on one checkout never write the same file. Rule text: `.claude/rules/environment-and-shell.md` (Temp & scratch). Code: `.laiath/scripts/laiath_tmp.py` (scripts) and `.claude/hooks/_tmp_layout.py` (hooks, same algorithms; `.claude/hooks/tests/meta/test_tmp_layout_drift.py` pins them equal).

## Layout

| Path | Scope | Holds | Swept |
|---|---|---|---|
| `.laiath/tmp/run/<pid>-<rand>/` | per process | private TMPDIR, `.owner` stamp, root-walk sentinels | 24 h, skipped while the owner pid is alive |
| `.laiath/tmp/s/<sid8>/` | per session | hook state, logs, fixed-name files of one session | 7 days after last use |
| `.laiath/tmp/t/<task>/` | per task | remote-run logs, probe binaries, task logs | 30 days after last use |
| `.laiath/tmp/shared/` | cross-session, safe to share | files whose content is identical for any writer | never |
| `.laiath/tmp/worktrees/` | shared on purpose | task worktrees | removed by `worktree_finish.py --remove` |
| `.laiath/tmp/cargo-target` | shared on purpose | one cargo target dir for all worktrees | never (cargo locks it; concurrent builds serialise; set `CARGO_TARGET_DIR` per worktree to opt out) |
| `.laiath/cache/` (or `$LAIATH_CACHE_DIR`) | per checkout | `refs/`, `venvs/bfcl/`, `scratch/<task>/` | 30 days, only subdirs that carry `.owner` |

## Keys

- Session id: the single distinct value among env `CLAUDE_CODE_SESSION_ID`, `CLAUDE_SESSION_ID`, `LAIATH_SESSION_ID` (conflicting values count as none), else the hook payload `session_id`.
- `<sid8>`: the session id reduced to filename-safe characters, first 8 characters. Without any session id the key is `p<parent pid>`, never a shared literal. Limit: a Bash call with no session env falls back to the parent pid, stable only while the parent shell is.
- `<task>`: basename of the task directory bound by the session's `.laiath/.sessions/<sid>.task` pointer, reduced to `[A-Za-z0-9_.-]`, at most 64 characters. A session with no bound task uses `no-task-<sid8>`, so task-less sessions do not share a directory.
- Every `session_dir`, `task_dir` and `cache_dir` call creates the dir and refreshes its `.owner` stamp; its mtime is the "last use" the sweep reads.
- Sweeps remove only entries older than the TTL whose owner process is gone; unstamped legacy directories are kept (`laiath_tmp.py --sweep --include-legacy` clears unstamped `run/` dirs older than 7 days by hand).

## Commands

```
python3 .laiath/scripts/laiath_tmp.py                 # per-process run root
python3 .laiath/scripts/laiath_tmp.py --session-dir   # .laiath/tmp/s/<sid8>
python3 .laiath/scripts/laiath_tmp.py --task-dir      # .laiath/tmp/t/<task>
python3 .laiath/scripts/laiath_tmp.py --cache-dir [NAME]
python3 .laiath/scripts/laiath_tmp.py --sweep         # prints the number of removed entries
```

Instruction text that needs a fixed file name writes `$(python3 .laiath/scripts/laiath_tmp.py --session-dir)/<name>`, never `.laiath/tmp/<name>` directly. The lint `.claude/hooks/tests/core_gates/test_tmp_location_lint.py` (scan 5) fails on a new fixed `.laiath/tmp/<name>.(log|sh|json)` in agent, command and rule text, and (scan 4) on a new outside-repo cache writer without a `cache:`-class allowlist reason.

## Legacy fallback and `LAIATH_CACHE_DIR`

The cache root is env `LAIATH_CACHE_DIR` when set, else `<checkout>/.laiath/cache`. When a caller names a legacy location (for example `~/.cache/laiath/refs`), the new subdir does not exist and the legacy one does, the legacy path is returned and one stderr line says so. Nothing is moved or copied automatically; copy it by hand or set `LAIATH_CACHE_DIR`. The session-start block `tmp-layout` lists the outside-repo caches still in use (names only).

## In-repo exceptions

- Root dirs `ci-reports*/` are gitignored output of `workloads/ci-profiles/resolve_ci_profile.py`; one directory is shared by every run of a checkout. The repo-ult lock sits beside them.
- `.machine-liveness.json` has a single writer that replaces it atomically (write to a sibling, then rename), so readers never see a partial file.
- `.step-usage-state.json` is a stale ignore line: the `.gitignore` entry names a file no code writes any more.

## Sanctioned outside-repo paths

| Path | Why it stays outside |
|---|---|
| `~/.cache/laiath-setup` (override `LAIATH_SCRATCH_DIR`) | `tools/setup/bootstrap_env.sh` runs before a checkout `.venv` exists |
| `%LOCALAPPDATA%` tool installs | `skills/debug/live_capture/install_tools_windows.py` installs user-requested debugger tools that must outlive a checkout |
| `~/laiath-models` | multi-GB model weights shared by all checkouts (`.laiath/scripts/model_source.py`) |
| `<gguf dir>/mc-rank-cache` (override `LAIATH_MC_CACHE_DIR`) | multicard rank-file cache beside the model it belongs to |
| remote-box paths (`/tmp/...`, `$HOME/.cache/...` on an ssh target) | not on this host |
| roots named in `LAIATH_SCRATCH_ROOTS` | opt-in by the user, off by default |

## Liveness limits

The sweep keeps a directory while its owner process is alive or its `.owner` mtime is inside the TTL. The `s/` and `t/` dirs created by the CLI (`laiath_tmp.py --session-dir`, `--task-dir`) are owned by a short-lived command, so no owner process stays alive for them: they are protected only by the TTL (7 and 30 days after last use). A session idle longer than its TTL can lose its `s/<sid8>/` files; the next call recreates the dir empty.

## Lint

`.claude/hooks/tests/core_gates/test_tmp_location_lint.py` scan 6 covers `.sh .bat .cmd .ps1` files (under the hook, script, skill, tool and workload dirs) and `laiath/crates/*/src/**/*.rs`. A `.rs` file is scanned only up to its first `#[cfg(test)]` or `#[cfg(all(test` line, so test modules that follow are not scanned.

## Residuals

1. The `/tmp`, `/var/tmp` and `/dev/shm` allowances in the write gates (`SCRATCH_ROOTS` in `.claude/hooks/plan-write-gate.py`, `SANCTIONED_SCRATCH_PREFIXES` in `.laiath/scripts/task_laiath.py`) remain; `/mnt/` also matches paths inside a checkout under `/mnt`.
2. Fixed log names in `skills/` and `docs/` example text (for example `skills/pipeline/laiath-memory-leak-detection.md`) and inside test strings are not edited.
3. A task `scratch/` can still hold a `.venv`; nothing prevents it.
4. `$LAIATH_CACHE_DIR` outside the checkout is not accepted by the `_TMPDIR` rule of the write gate; not needed for the in-repo default.
