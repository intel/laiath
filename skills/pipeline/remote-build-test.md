# Remote build and test (S-597)

Run a build or a test command on a named remote box against the working tree you are editing, without hand-made
tar/scp lines and without rediscovering which extra files the build needs. Use it whenever a ULT row, an `ra` check
or a testset case must run on a box other than the generator box (for example because the code under test has a
runtime capability gate that the local box does not satisfy; plan picks the box from the machine facts).

This skill uses `remote_test.py --box <user@host>` and neither `$LAIATH_GPU_EXEC` nor `exec_target.py`; the rule is in `.laiath/workflow.md` "Remote execution rule". The exceptions are the `--container` and `--workdir` sections below, whose command a task may set as its `LAIATH_GPU_EXEC` / `LAIATH_GPU_SYNC`.

## Recipe
One command, `.laiath/scripts/remote_test.py`: it ships the tree with each side file, builds offline from a cargo
cache, and takes `--image`, `--cache` and `--dry-run`; the box, the image and the cache are arguments, never defaults:

```
python .laiath/scripts/remote_test.py --box <user@host> [--image <img>] [--gpu] [--cache <dir>] [--online] \
    [--dry-run] -- <command...>
```

What it does, in order:

1. **Tree.** Ships `laiath/` of the working tree, uncommitted files included, without any `target` or `.git`
   entry. It also ships each side file: a file outside `laiath/` that a crate build script reads through a `../`
   path (found by scanning `laiath/crates/*/build.rs`, not from a list), at its repo-relative place, so the build
   script's default path resolves with no env hint. A file outside `laiath/` that a crate `.rs` file compiles in
   with an `include_str!` / `include_bytes!` `../` literal ships the same way. A side file named by a build script but absent from the tree is
   reported as `REMOTE-TEST-WARN side-file-missing`.
2. **Run.** With `--image`, `docker run --rm` of that image (`--device /dev/dri` with `--gpu`). The cargo cache
   (`--cache`, default `$HOME/.laiath-linux-build-cargo` on the box) is mounted as `CARGO_HOME`, so a second run
   needs no network. The build is offline (`CARGO_NET_OFFLINE=true`) unless `--online`; the cache must already hold
   the crates (run once with `--online` on a box that has network). `setvars.sh` is sourced when present, and the
   shipped files are chowned back to the ssh user so the remote dir can be removed. Without `--image` the box
   shell runs the command (offline env, `~/.config/laiath/env.sh` sourced when present, `$HOME/.cargo/bin` on
   PATH: the ssh shell is non-login, so a rustup cargo is otherwise not found, exit 127). The workdir is `<remote dir>/laiath`.
3. **Report.** The first line is `REMOTE-TEST box=<box> image=<img|none> tree=<12 hex> side=<n>` (`tree` is the
   hash of the shipped file list, `side` the number of side files); then the command output. The exit code is the
   command's; 255 means ssh or the shipping failed (`REMOTE-TEST-ERROR <step>`). The remote dir is removed.

`--dry-run` prints the composed ssh lines and the tar list and runs nothing: use it to check that the side files
and the tree are what you expect before the first real run. One command argument is a shell string (`a && b`);
several are quoted and joined.

A test that skips itself for a missing capability still exits 0: run it with its output visible (for a cargo test,
`-- --nocapture`) and keep the row's `gate:` record, so a skip is caught and the row is not counted as a PASS.

## Not this

- A per-task tar/scp line: it drops the side files and the offline cache, which is what this script keeps.

## `--container`: run inside an existing container

`--container <name>` docker-execs into a RUNNING container on the box instead of `docker run`. The name is required,
has no default and is never guessed; a task that must not touch other containers simply never passes their names.
It excludes `--image`, `--gpu`, `--cache` and `--online` (exit 2): the container already has its devices, cargo
cache and environment.

```
python .laiath/scripts/remote_test.py --box <user@host> --container <name> [--dry-run] -- <command...>
```

- **Ship.** Tracked plus untracked-not-ignored files under `laiath/` (minus `target`), `workloads/`, `tools/`,
  `.laiath/scripts/`, `skills/`, plus every file under `$LAIATH_TASK_DIR` when set, as tar over ssh into
  `docker exec -i <name> flock /tmp/laiath-remote-test-ship.lock bash -c <ship script>`. The script unpacks the tar
  into a staging dir under `/work`, then `rename`s only the files whose content or exec bit changed into place, so a
  command already running in `/work` (a cargo build) never reads a half-written file. Additive: nothing is deleted, so
  `/work/laiath/target` persists; there is no clean step. The container-local `flock` (util-linux, needed in the
  container) runs one extraction at a time: concurrent wrapper calls (a case and the run's machine sampler) otherwise
  race on the same names.
- **Run.** `docker exec -i -w /work <name> bash -lc '[ -f ~/.config/laiath/env.sh ] && . ~/.config/laiath/env.sh; cd /work && <cmd>'`.
  First line `REMOTE-TEST box=<box> container=<name> tree=<12 hex>`; the exit code is the command's.
- **`--sync`** (no command): the `LAIATH_GPU_SYNC` hook, contract of `local_sync.py`. Env in `LAIATH_SYNC_COMMIT`,
  `LAIATH_CASE_CMD`, `LAIATH_TASK_DIR`. It refuses (exit 1, reason on stderr, no `SYNCED` line) when the tracked files
  it would ship differ from `LAIATH_SYNC_COMMIT` (HEAD on a clean tree, or validation_status's snapshot commit of a
  dirty one); otherwise it ships, then prints `SYNCED <full sha>` and
  `EXEC cd '/work' && <cmd>`.

Set the box and container per machine in your local notes (`~/.claude/CLAUDE.md` or gitignored `CLAUDE.local.md`),
never in this file:

```
LAIATH_GPU_EXEC='python .laiath/scripts/remote_test.py --box <user@host> --container <name> --'
LAIATH_GPU_SYNC='python .laiath/scripts/remote_test.py --box <user@host> --container <name> --sync'
```

The container's workdir is `/work`.

When the box is named in a prompt (env not set at launch), record the same two wrappers per task with
`python .laiath/scripts/gpu_target.py set <task> --exec '<EXEC wrapper>' --sync '<SYNC wrapper>'`; validation_status,
repo_ult, machine_facts and the monitor's machine-watch then use it without a restart.

Second box: name it with `python .laiath/scripts/gpu_target.py set <task> --name <n> --exec '<wrapper>' --sync '<wrapper>'`
(the `set` without `--name` box is `primary`). Run on it with
`LAIATH_GPU_BOX=<n> python .laiath/scripts/validation_status.py run ...` (an unknown name exits 2 `BOX-UNKNOWN`), and register that
runner item with `python .laiath/scripts/subtasks.py add --owner runner --box <n> ...` (or `--owner executor` for the executor) so the summary shows `@<n>`.
Each run record carries `box: {exec, host, gpu, name}`. A case's `boxes:` key (default `[primary]` for perf cases, `any` otherwise)
decides which box's PASS counts; a PASS from another box leaves the case `stale` with reason `box`; a record without `box` counts as `primary`.

A bare-ssh `LAIATH_GPU_SYNC` hook and the stamp contract: `docs/harness/gpu-sync-contract.md` (helper `.laiath/scripts/remote_sync.py`).

## `--workdir`: bare box without docker

`--workdir <dir>` ships the same file set as `--container` into `<dir>` on the box shell (use `$HOME/...` or an absolute
path; one workdir per task, e.g. `/home/<user>/laiath-<task-short>`), runs through `bash -lc` (oneAPI `setvars.sh` and
`~/.config/laiath/env.sh` sourced when present, `$HOME/.cargo/bin` on PATH, `CARGO_NET_OFFLINE=true`) and supports
`--sync` with the same contract (`SYNCED <sha>`, `EXEC cd '<abs dir>' && <cmd>`). The ship refuses (exit 1) a dir that
holds `.git` or is non-empty without the marker `.laiath-remote-workdir`; it serializes with `flock` or a `mkdir` lock.
It excludes `--container`, `--image`, `--gpu`, `--cache`, `--online`.

With `LAIATH_SYNC_TREE=base` (set by `validation_status.py ra`), `--sync` (both `--workdir` and `--container`) skips the
tree-dirty check (the commit must still exist, else `commit-unknown`) and ships the commit's blobs under the shipped
roots (file mode and exec bit from the commit tree), not the working-tree files; files under `$LAIATH_TASK_DIR` still
ship from the working tree. The header line gains ` tree=base`; `SYNCED`/`EXEC` lines are unchanged.
In base mode the ship target is `<workdir>.base` (after the `$HOME` resolution and a trailing-`/` strip: `--workdir /x/`
-> `/x.base`), so the HEAD dir is never overwritten; `--container` + base is refused (exit 1, `base-needs-workdir`).

Both modes (`--workdir` and `--container`) ship through one body (`_ship_body`): every committed name under the shipped
roots ships the commit blob (LF, git mode, symlink), also in HEAD mode; untracked-not-ignored names ship from the
working tree; a tracked task-dir file unchanged against the index ships its index blob, a modified or untracked one its
working-tree bytes. `tar -m` gives box-clock mtimes. The stream ends with the zero-length member `.laiath-ship-complete`;
the body refuses (rc 1, `ship incomplete`, nothing moved) without it, and any ship error (a failed git read, a broken
pipe) kills ssh, prints `REMOTE-TEST-ERROR ship` and returns 255, never `SYNCED`. Prune runs first: names of the previous
`<dir>/.laiath-shipped` list that the new list drops and that lie under the shipped roots are removed (symlink or file
`rm -f`; a real dir is skipped), then each parent dir bottom-up gets `rmdir` (empty dirs only, never the target dir);
a real dir in the way of a file is `rmdir`'d first. `target/` and unlisted files are never touched. The header gains
`commit-tree=<tree>` after `tree=<hash>`; `SYNCED` and `EXEC` use the full 40-hex commit (`git rev-parse --verify
<c>^{commit}`). `_sync_check` drops a name that `git diff <commit>` reports from the tree-dirty list when the real index
does not hold it and it is a gitlink of the commit or its working-tree bytes equal the commit blob (the untracked files
and nested repos of a `git add -A` snapshot); any other difference stays `tree-dirty`.

```
LAIATH_GPU_EXEC='python .laiath/scripts/remote_test.py --box <user@host> --workdir <dir> --'
LAIATH_GPU_SYNC='python .laiath/scripts/remote_test.py --box <user@host> --workdir <dir> --sync'
```

### `LAIATH_GPU_NO_SHIP=1`: exec after a sync never re-ships

`validation_status.py run`, `run --tier` (`cmd_run_many`), `ra` and `probe` set `LAIATH_GPU_NO_SHIP=1` in their own
process when `LAIATH_GPU_SYNC` is set (they sync before every tree-dependent exec and stop when the sync fails). In exec
mode (no `--sync`) with `--workdir` or `--container`, `remote_test.py` then ships nothing, prints `SHIP-SKIPPED no-ship-env`
and applies a cwd rule with `--workdir`: it `cd`s into the dir only when the dir holds `.laiath-shipped`; otherwise it
prints the stderr note `remote_test: no-ship-unsynced <dir>; cwd stays $HOME` and runs the cmd anyway (never refused,
rc is the cmd's own, the dir is never created or written). A base-tree cmd carries its own `cd '<wd>.base' && ...` and
a tree-free cmd runs in `$HOME`. `--container` has no guard (`cd /work`; `/work` always exists). The switch is read from the `env` argument of
`main` (`os.environ` when none), on the host only, never part of the cmd text. `--sync` ignores it (it always ships),
the plain `--box` path (temp dir, no `--workdir`) ignores it, and `_run_shell` strips it from local shells (local cases,
local RAs, their drivers) so those ship as before. Any other caller (ad-hoc or debug exec) ships the working tree as before.
The case path joins the sync's `EXEC cd '<dir>' && <first line>` with the whole cmd: `cd '<dir>' && { <cmd>` + newline +
`}` (`_sync_exec_override`).

### Box Python modules for gpu cases (bare box)

Case cmds pick `python3` from the PATH that `~/.config/laiath/env.sh` sets. On a bare box that is the user venv
`~/laiath-venv/bin` (listed first). Nothing ships or installs Python modules there. A missing module shows up as a case FAIL
(`.../python3: No module named pytest`), not as an env INCONCLUSIVE (HG-021). The `workloads/tests_e2e` rows import
`pytest` (conftest) and `requests` (test_chat_template_minijinja). The modelenable drivers import `numpy`, and `yaml` is optional.
Before the first gpu sweep, check the box:

```
ssh <box> '~/laiath-venv/bin/python3 -c "import pytest,requests,numpy,yaml"'
```

Install what is missing into the user venv, through the proxy env.sh exports. This needs no sudo. On box
ops@192.0.2.12 (Python 3.14.4, 2026-12-09) it installed pytest 9.2.0, requests 2.34.2, urllib3 2.8.0, pluggy 1.7.0,
iniconfig 2.3.1, charset_normalizer 3.5.3 and certifi 2026.11.20.

```
ssh <box> 'bash -lc ". ~/.config/laiath/env.sh; ~/laiath-venv/bin/pip install pytest requests"'
```

A new box may have no `~/laiath-venv` at all, and its env.sh may not put it on PATH. Then `python3` is the system
interpreter (externally managed, no pip installs). S-586 Tier B cases (`me_tierb.py` + `tools/tok-conformance/compare*.py`)
also need `transformers` and `tokenizers`, plus the HF checkpoint dir that the case's `H=` names. AutoTokenizer reads
only the tokenizer, template and config files, so the safetensors weights are not needed. To make a new box match one
that already passes, copy the working box's venv and HF files:

```
ssh <ok-box> '~/laiath-venv/bin/python3 -m pip freeze' > .laiath/tmp/freeze.txt; scp .laiath/tmp/freeze.txt <box>:~/
ssh <box> '. ~/.config/laiath/env.sh; python3 -m venv ~/laiath-venv && ~/laiath-venv/bin/pip install -r ~/freeze.txt'
ssh <box> 'echo "export PATH=\"\$HOME/laiath-venv/bin:\$PATH\"" >> ~/.config/laiath/env.sh'
# copy tokenizer.json tokenizer_config.json chat_template.jinja tiktoken/ config.json special_tokens_map.json (+ small json) to the same H= path, compare sha256
```

Box ops@192.0.2.10 (2026-12-16, S2Q V12 `ENV-MISSING tier-b transformers`) got this setup from ops@192.0.2.12:
42 packages (transformers 5.27.0, tokenizers 0.23.3, huggingface_hub 2.6.0) and `/laiath/models/Inkling-2-Mini` without
weights. After that, V12 passed: 68/68 bit-identical.
