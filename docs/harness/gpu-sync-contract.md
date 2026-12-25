---
type: reference
---
# LAIATH_GPU_SYNC hook contract

`validation_status.py` runs a GPU case on a box other than the one it runs on through two env commands:
`LAIATH_GPU_EXEC` (wrapper that runs the case command) and `LAIATH_GPU_SYNC` (hook that puts the commit's tree on the box and
tells the harness where). This file is the contract of the sync hook. Three hooks implement it.

## Env in

| Variable | Meaning |
|---|---|
| `LAIATH_SYNC_COMMIT` | full sha of the commit whose tree must be on the box (required) |
| `LAIATH_CASE_CMD` | the case command, echoed into the `EXEC` line |
| `LAIATH_TASK_DIR` | repo-relative task directory whose files ship too (required by `local_sync.py`, optional for `remote_sync.py`; an absolute or out-of-repo path is refused) |
| `LAIATH_SYNC_TREE` | `base` when the commit is a baseline (`run --at-base`) instead of HEAD |

## Stdout lines and their order

On success a hook prints exactly these lines, in this order, and exits 0:

1. `SYNCED <sha>` the commit now on the box
2. `EXEC cd '<dir>' && <LAIATH_CASE_CMD>` the command validation_status runs through `LAIATH_GPU_EXEC`
3. `STAMP <dir>/.synced_commit` the stamp file path on the box

`SYNCED` is never printed on a refusal or failure: the reason goes to stderr.

`STAMP` is a MUST for every remote hook (a hook that ships files to another machine). It names the `.synced_commit` file that
holds the shipped sha. validation_status reads it through `LAIATH_GPU_EXEC` before and after the run and compares it with
`<sha>` (stale-binary guard). `local_sync.py` is exec=local and prints no `STAMP` line.

A hook that prints no `STAMP` line is not refused: validation_status prints `STAMP-CHECK skipped: hook printed no STAMP line`,
writes `WARNING: STAMP-CHECK skipped: hook printed no STAMP line` to stderr, records `stamp_check: skipped` in the run record
evidence, and runs the case without the before/after check. (The validation_status side is implemented in `.laiath/scripts/validation_status.py`.)

## Exit codes

| rc | Meaning |
|---|---|
| 0 | synced; the three lines above are on stdout |
| 1 | refused or remote failure (unknown commit, bad task dir, quote in dest, ship failed, dirty tree); reason on stderr, no `SYNCED` |
| 255 | ssh failure (transport); stdout carries `REMOTE-SYNC-ERROR ship` (`remote_sync.py`) or `REMOTE-TEST-ERROR ship` (`remote_test.py`). The run is `infra-interrupted` and rerunnable, never a test fail |

## The `.synced_commit` stamp

The ship script (`remote_test.ship_script`) removes `.synced_commit` right before it changes the first file of the tree
(`rm -f "$W/.synced_commit"` on the first changed or deleted file) and writes it last, through a tmp file and `mv`, once every
file is in place. A ship that changes nothing keeps the old stamp and rewrites it with the new sha. A crash or ssh loss between the
two leaves no stamp, so a later check reads it as stale rather than trusting a half-shipped tree.

### Ship id (`.synced_ship`)

The sha alone cannot tell X -> Y -> X re-ships apart, so the ship script keeps a ship id beside the stamp in the same dir.

- Writer: the ship script removes `.synced_ship` together with `.synced_commit` at the first change, and a stamped ship
  (`stamp_sha` set) writes a new id (`<epoch>-<6 chars>`, tmp file and `mv`) BEFORE it writes the stamp, whenever the tree changed
  or no id exists. An exec ship (no `stamp_sha`) only removes it. `STAMP` line text is unchanged.
- A no-op ship keeps the id. The id is optional for other hooks: absent on both sides means a sha-only compare.
- An after-check whose sha matches but whose id differs from the before-check is `stamp-changed` (`remote_guard.check_stamp_ship`
  verdict `reshipped`).
- Readers read the stamp BEFORE the id (readers take no flock): the writer removes both at the first change and writes the
  id before the stamp, so a stamp-then-id read never pairs an old id with a re-written stamp.
- Mixed writers: every writer of a dest that carries `.synced_ship` MUST remove it at its first change (or must not share
  the dest). A `remote_test.py` older than this change removes only `.synced_commit`, so an old-writer re-ship over a dest that
  holds an id keeps that stale id and is missed: a documented limitation, no worse than the sha-only compare.
- Transition: a tree stamped before this change has no id; a no-op stamped ship by the new script writes one, so a case whose
  before-check read no id gets `reshipped` (INCONCLUSIVE) once although no file changed: a one-time false positive, rerunnable. It happens only when a no-op stamped ship by the new script runs during the case (or kult job); the case's own sync hook writes the id before the before-check, so a single run after the upgrade is not affected.
- A ship that removes future-mtime files under `*/target/*` counts as a change (stamp and id removed, new id written).

## The mtime rule

- The tar is extracted with `tar -m`: extracted files take the remote extraction time, never the local mtime (no mtime
  preservation, so local-vs-remote clock skew cannot make a new file look older than a cached build product).
- Files are compared by content (`cmp`) plus exec bit; an unchanged file is not touched, so its mtime and any build cache that
  depends on it stay as they were. Changed files are renamed into place from a staging dir (atomic for a concurrent reader).
- Future-mtime cleanup: after the rename, files under `*/target/*` whose mtime is more than 60 s ahead of the remote clock are
  removed, and `FUTURE-MTIME removed n=<k> first=<path> outside=<o>` is printed (`o` counts such files outside `target/`, which are
  reported but kept). The next build regenerates them.

## Base tree rule per hook

- `local_sync.py`: HEAD of the PR (`intake.head_sha`) uses the intake worktree; any other commit or `LAIATH_SYNC_TREE=base`
  uses a baseline worktree. The tree must be at that commit and clean (tracked files).
- `remote_test.py --container --sync`: ships the working tree; refuses when the shipped tracked files differ from the commit
  (HEAD on a clean tree, or the validation_status snapshot commit of a dirty one). A base commit passes only on the same terms.
- `remote_sync.py`: ships `git archive <sha>`, the commit's tracked content, never the working tree, so any commit works and
  `LAIATH_SYNC_TREE=base` changes nothing (the named commit is always the one archived).

## Deletion rule

`remote_sync.py` ships with a manifest: the ship script writes `.synced_manifest` (sorted names of the shipped files). On the next
ship, only names the previous `.synced_manifest` listed and the new tar lacks are deleted (names that are absolute or contain `..`
abort the ship with rc 1). Files the manifest never listed (for example `target/` and anything the box created) are never deleted.
`remote_test.py --container --sync` is additive: nothing is deleted.

## The three hooks

| Hook | Use when |
|---|---|
| `.laiath/scripts/local_sync.py` | exec=local (same machine, pr-review worktrees); no files move |
| `remote_test.py --container <name> --sync` | the box runs a docker container with `/work` and util-linux `flock`; ships the working-tree files, any untracked-not-ignored file included |
| `.laiath/scripts/remote_sync.py` | a bare-ssh box with no container; ships any commit exactly, takes `--box`, `--dest`, optional `--ssh` |

`remote_sync.py` serializes concurrent ships with `flock .laiath-ship.lock` in `<dest>`.

## Example values

```
LAIATH_GPU_SYNC="python .laiath/scripts/remote_sync.py --box <b> --dest <d>"
LAIATH_GPU_SYNC="python .laiath/scripts/remote_sync.py --box user@host --dest <box-workdir> --ssh 'ssh -p 2222 -o BatchMode=yes'"
LAIATH_GPU_SYNC="python .laiath/scripts/remote_test.py --box user@host --container laiath-oneapi --sync"
LAIATH_GPU_SYNC="python .laiath/scripts/local_sync.py"
```

Each is paired with a `LAIATH_GPU_EXEC` that runs the `EXEC` line's command on the same box.
