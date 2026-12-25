# Open-source parity playbook

> How writers (people and agents) keep one source tree correct for every checkout. Breakage comes from text and code that name something that a public checkout cannot see. This file names classes and procedures, not concrete values; public files carry no concrete values. Examples here use RFC 5737 / RFC 2606 values and role words.

## 1. Purpose and flavours

Text or code that names a host, account, path or pointer that only some checkouts can reach turns into a dead pointer, a hard-coded remote name or a host name nobody outside can reach. The scanner and the catalog below catch these before commit and push.

Two flavours of a checkout exist, and only these two words are used in durable text:

| flavour | meaning |
|---|---|
| `full` | the internal-only extension tree (`an internal-only file`) is present |
| `public` | it is absent; pointers to it are expected and informational, never an error |

Read the resolved facts with `python3 .laiath/scripts/laiath_resolve.py show [--json|--brief]`: flavour, `embargo_present`, base remote and branch (with the source of each), and the endpoint environment variables (set or unset, never a secret value). The session-start block prints the same short form after start, clear and compaction, so main and subagents see it without probing paths.

## What `an internal-only file` means

`an internal-only file` is the root of an internal-only extension tree that exists only in some checkouts. When it is absent (the public checkout) a path or pointer to it is expected and informational, never an error. The resolver reports `flavour: public` (absent) or `flavour: full` (present). Do not probe for the directory yourself: read the flavour once from the resolver, or call `embargo_path(rel)` in `.laiath/scripts/laiath_resolve.py`, which returns the path or `None`.

## 2. Rules for writers

1. No literal host, IP address, account, home or mount path, project codename or abbreviation, base-remote name, proxy or mirror endpoint in source, scripts, hooks, tests, instructions or docs.
2. In prose use a role placeholder: `<base-remote>/<base-branch>`, `<upstream-slug>`, `<host>`, `<user>`. In code call the resolver (`base_ref`, `flavour`, `endpoints`) or read an environment variable with a neutral default.
3. Before reporting done run `python3 .laiath/scripts/scan_refs.py --staged --surface precommit`. Fix each hit, or register a legitimate pattern or exception with `scan_refs.py add` (section 4).
4. Dispatch prompts for writer agents cite `.claude/rules/behavioral-guidelines.md` section 12.

## 3. Situations catalog

Each row group states how to Detect, Correct and Verify.

### 3.1 A new host name or IP address
- Detect: `scan_refs.py --staged` reports a `host` or `ip-net` class finding; reviewing a diff, any dotted name or address that is not an RFC 2606 / RFC 5737 example.
- Correct: replace by `<host>` / a documentation address in docs; in code read an environment variable. If the value is genuinely internal and recurring, register it in the catalog (section 4).
- Verify: `scan_refs.py --tree <dir> --surface export` exits 0 on the changed paths.

### 3.2 A new account or path
- Detect: findings of class `user` or `path` (a personal home directory, a `/mnt/<user>/` style mount, a lab account name in a comment or an `#[ignore]` reason).
- Correct: `<user>` / `$HOME` / an environment variable (`LAIATH_*_DIR`); in tests, a skip helper that names the variable, not the account.
- Verify: scanner clean; the test still skips with an actionable message.

### 3.3 A new codename or abbreviation
- Detect: a team or project short name used as an identifier in comments, logs or doc titles; findings of class `codename`.
- Correct: say what the thing is in words. If it must be kept for a while, register it in the catalog with action `warn`, and plan the rewrite.
- Verify: scanner count for the entry goes down, never up (diff modes judge only added lines).

### 3.4 A new internal-only skill, tool or doc
- Detect: the file is useful only with internal systems or hardware.
- Correct: move it under `an internal-only file` and leave one pointer line `an internal-only file<path> (internal only)` where users look for it; index pooling code stays guarded by the flavour.
- Verify: `scan_refs.py embargo-deps` shows the new pointer as `doc-pointer` and no `hard` hit.

### 3.5 A new script that needs a remote
- Detect: a literal remote name or `origin/main` in a script or hook.
- Correct: `from laiath_resolve import base_ref` (imported by path, as the pre-push hook does). The precedence is environment variables, then `.laiath/worktree.yaml` `base:` (unless `auto`), then git detection (a remote matching a `canonical:` slug, preferring `upstream` over `origin`), then `origin/main`.
- Verify: unit tests with a throwaway repository and a remote of any name.

### 3.6 A new test that needs model weights or hardware
- Detect: a test that panics or fails with a path or account in the message when the weights are absent.
- Correct: read the model root from an environment variable; call the shared skip helper so the test reports `skipped: <VARIABLE> not set`; never name a lab account or mount in the reason.
- Verify: run the test on a machine without the variable: skipped, not failed.

### 3.7 A new documentation link
- Detect: a link or URL whose target is an internal web page, short link or CI job.
- Correct: link a repository path, or describe the page in words. Build badges and CI links point at the repository's own home.
- Verify: `scan_refs.py --export-tree` reports no dead link.

### 3.8 A new committed log, result or state file
- Detect: `git ls-files` shows a machine-state, trace or result file; findings of class `path`.
- Correct: do not commit it. Untrack it, add a `.gitignore` entry, or move the sample to a sanitized fixture.
- Verify: the file is absent from `git ls-files` and from an export tree.

### 3.9 History, commit messages and tags
- Detect: `ref_lint.py log` (task-local ids in messages) and a manual `git log` scan; the scanner judges files, not history.
- Correct: never rewrite shared history. Keep commit messages self-contained (`.claude/rules/behavioral-guidelines.md` section 11).
- Verify: `ref_lint.py log` reports no task-local id in the new messages.

### 3.10 Third-party code and licenses
- Detect: a vendored file without its own header; a directory with a `LICENSE`, `COPYING` or `NOTICE` not listed in `THIRD_PARTY_NOTICES.md`.
- Correct: keep the upstream header, list it in the notices file; first-party files carry the project header (`.claude/rules/behavioral-guidelines.md` section 10).
- Verify: `python -I tools/add_license_headers.py --dry-run` lists only intended files.

## Embargoed items and pointers

Three rules:
1. State the dependency once: instructions say "if embargo present" (the resolver's `embargo_present`), not a per-path probe.
2. Durable text refers to an embargoed item only as `an internal-only file<path> (internal only)`, or inside an `` block (marker blocks are dropped from the public tree). A bare internal-tree path in a public markdown file is a catalog finding.
3. Scripts use `embargo_path(rel)` and treat `None` as absent, with no message and no exception.

Dependency classes (printed by `python3 .laiath/scripts/scan_refs.py embargo-deps [--format text|json]`, which lists every non-embargoed file that names the tree, with line and class, and a count table; exit 1 only on `hard`):

| class | meaning | action |
|---|---|---|
| `hard` | code or build needs an embargoed file | must not exist in the public tree; move the file out of the embargo or guard the use |
| `optional-runtime` | code falls back when the path is absent | keep, make sure the fallback is silent |
| `index-pointer` | index or skill pooling code guarded by an existence check | keep |
| `doc-pointer` | prose or link | use the pointer convention above |
| `exclude-glob` | a path glob in a selection map, an ignore file or a script | harmless |

To embargo a file: move it under `an internal-only file`, run `scan_refs.py embargo-deps`, replace each now-dangling reference with the pointer convention, and run `scan_refs.py --export-tree`.

## 4. How to expand the catalog

Catalog: `docs/harness/oss-parity-catalog.yaml` (generic shapes). The loader also merges an internal-only overlay when one is present; in a public clone only the public rules run and the scanner prints that notice.

Add one entry in one step:

```
python3 .laiath/scripts/scan_refs.py add --id <kebab-id> --class <class> --kind literal|regex|cidr \
    --pattern <p> --positive <text that must match> --negative <text that must not> \
    [--overlay internal|public] [--action-export block|warn|redact|rewrite-neutral|ignore]
```

- Fixture rule: every entry has at least one positive and one negative fixture; the loader asserts them, so an entry without fixtures, or one that does not behave as declared, fails the catalog tests.
- Overlay choice: a concrete value (a real host, net, account, codename) goes to the internal-only overlay, since writing it in the public catalog would publish it; a generic shape goes to the public catalog. The default is the internal overlay when the internal-only tree exists.
- `allow` lists path-scoped exceptions with a reason (a test fixture that creates a throwaway remote; a doc that must name the shape); prefer `allow` to loosening a pattern.
- Rollout: an entry that would hit existing debt starts with a `warn` action or a `rollout_until` date; diff modes (`--staged`, `--diff`) judge only added lines, so debt never blocks daily work. Flip to `block` once the debt is cleared.

## 5. Enforcement map

| surface | mechanism | first release |
|---|---|---|
| pre-commit | `tools/githooks/pre-commit` runs `scan_refs.py --staged --surface precommit`; install with `python3 .laiath/scripts/install_git_hooks.py` (`--check`, `--uninstall`) | warn |
| pre-push | `.claude/hooks/pre-push-harness-check.py` runs `scan_refs.py --diff <resolved base> --surface prepush` beside `ref_lint`; a missing base prints a visible warning | new hits block |
| export | the catalog scan runs on an export tree (`scan_refs.py --export-tree`) together with the dangling-pointer check | block |
| agent self-audit | `.claude/rules/behavioral-guidelines.md` section 12 and `.claude/commands/laiath/finish-work.md` | mandatory before done |
| rollout flag | environment variable `LAIATH_OSS_SCAN_ROLLOUT` (`warn` or `block`) overrides every blocking action to a warning | per surface default |

Scanner exit codes: 0 clean or warnings only, 1 blocking finding, 2 usage or catalog error (fail closed), 3 public-only run with nothing to check. Skipped (binary, unreadable) files are listed, never silent.

### 5.1 Catalog `enforce` field
- `enforce: true` on a catalog entry marks a rule that stays blocking when `LAIATH_OSS_SCAN_ROLLOUT=warn` would otherwise downgrade it; default `false`.


an internal-only file
