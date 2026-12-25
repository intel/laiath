# Task isolation and worktree development flow

Status: design of record for task isolation by git worktree. Owner scripts: `.laiath/scripts/worktree_create.py`, `worktree_merge.py`, `worktree_finish.py`, `common/paths.py`; hook side `.claude/hooks/_task_pointer.py`. Config: `.laiath/worktree.yaml`.

## Goal

Several conversation sessions run against one checkout at once. Each must see only its own task, and code changes must never land on the primary checkout's `main`. Every code change is developed on a feature branch in a worktree; parallel parts of one task use sub-worktrees that merge back into the task's branch; task records live once, in the primary hub, and outlive any worktree.

## The three levels

| Level | What | Branch | Directory | May edit code | Holds |
|---|---|---|---|---|---|
| L0 | primary hub | `main` (tracks nothing the task needs) | the primary checkout | never | durable task records `.laiath/tasks/`, the `worktree-archive/`, the script/hook sources of the checkout that launched the session |
| L1 | parent worktree | `feat/<slug>`, from `<base-remote>/<base-branch>` | `<primary>/.laiath/tmp/worktrees/<slug>` | yes (by `implement`/`debug`/`check` agents; main commits) | the task's code, its verification runs, the heavy builds and GPU runs |
| L2 | sub-worktree | `wp/<slug>/<n>`, from the current `feat/<slug>` HEAD | `<primary>/.laiath/tmp/worktrees/<slug>--wp<n>` | yes, for one WP | one parallel work package; merged into L1 and destroyed |

Depth is capped at 3 (L0, L1, L2): a sub-worktree has no children. Worktrees are flat siblings in git; the levels are the branch lineage. `wp/` is a separate prefix because `feat/<slug>` and `feat/<slug>/<n>` cannot both exist as refs. `main` and the primary checkout's tracked files are never changed by a task.

## Design bullets

### D1 Session-scoped task pointer and binding
- A session's task pointer is `.laiath/.sessions/<safe-sid>.task` (repo-relative task path). `safe-sid` replaces `[^A-Za-z0-9_-]` with `_`, at most 64 chars; the directory is gitignored.
- The sid comes from the hook payload `session_id`, else one distinct value of env `CLAUDE_CODE_SESSION_ID`, `CLAUDE_SESSION_ID` or `LAIATH_SESSION_ID`. A subagent (sidechain) payload takes its parent sid from `agent_transcript_path`.
- A session with a sid reads only its own file and never the shared legacy `.laiath/.current-task`. Only a caller with no sid (a test, a human shell, the headless launcher `LAIATH_HEADLESS_GOAL=1`) uses the legacy file.
- A session never inherits a task. A new, cleared or resumed session has no pointer until it binds with `task.py create` + `task.py start`, or `task.py resume`; `task.py current` prints the binding. SessionStart only prints a hint (resume candidates, else the first three active tasks) and never binds.
- Binding appends `{sid, at, cwd}` to `<task>/session-log.jsonl`, warns when another session touched the same task in the last 30 minutes, and prints `meta.worktree` so the agent can `cd` there.
- Several sessions may bind one task (an epic parent and child, a review session); per-session state stays separate (D6).

### D2 Code lives on a feature branch in a worktree
- `worktree_create.py <slug>` creates L1 from `<base-remote>/<base-branch>` (`.laiath/worktree.yaml` `base`), branch `feat/<slug>`, `--no-track`; it records `meta.worktree` {path, branch, slug, base} in the primary's `task.json`.
- Start the session inside the worktree (hooks resolve the project from `CLAUDE_PROJECT_DIR`/cwd and scripts walk up from cwd, so a session started elsewhere that later `cd`s is not safe). Agents edit by absolute path inside it. Commits go on `feat/<slug>` only. Nothing is committed to `main`; no push, PR or merge to a shared branch without authorization.
- The base is `<base-remote>/<base-branch>` (resolved by `python3 .laiath/scripts/laiath_resolve.py show`), not `origin/main` (`origin` may be a personal fork). Scripts that still hardcode `main` or `origin` are listed as known gaps (below).
- Provisioning copies the gitignored per-developer files (`.developer`, `.claim-audit-mode`, `settings.local.json`, `reference-repos.json`, `platforms/`) and symlinks `.laiath/tasks`.

### D3 Task records live in the primary hub
- Canonical `.laiath/tasks/` is the primary checkout's. In every worktree `.laiath/tasks` is a symlink to it, so prd, plan, WP briefs, check findings, ledgers and logs are written once and survive `git worktree remove`.
- Per-worktree (not shared, not durable): `.laiath/.sessions`, `.entries`, `.option-pipeline`, `.claim-ledger`, hook-error logs, `.laiath/tmp`. Destroy salvages only the list `salvage:` in `.laiath/worktree.yaml` (D5); `.laiath/tmp`, `.laiath/telemetry`, `.audit-loop-state*`, `.ralph-state*` and `.claim-gates-off` are NOT salvaged and are lost on destroy.
- Scripts (`entries.py`, `decide.py`) run from a worktree whose `.laiath/` holds no `.sessions` or `.entries` dir read the primary's (`common.paths.harness_state_root`); hooks keep `CLAUDE_PROJECT_DIR`.
- Per-WP scratch goes to `<task>/scratch/wp<n>/`. Temp and scratch stay under `.laiath/tmp/` of the checkout in use (worktrees themselves live under the primary's `.laiath/tmp/worktrees/`).
- Task dirs are reached lexically through the symlink (`plan-write-gate.py`, `protected-path-gate.py` match `<worktree>/.laiath/tasks/...` as written); they are not resolved to the primary path. Callers that run `git rev-parse --show-toplevel` inside a task dir resolve through the symlink to the primary (known gap below).

### D3a Worktree memory files are excluded from nested loading
- A session whose project dir is the primary checkout and that touches a file under `.laiath/tmp/worktrees/<slug>/` makes Claude Code attach that worktree's CLAUDE.md, AGENTS.md and `.claude/rules/*` as nested memory (about 43k tokens each, byte-identical to the primary copies, reloaded after every compaction), which thrashes autocompact.
- The tracked `.claude/settings.json` carries a top-level `claudeMdExcludes` list: `**/.laiath/tmp/worktrees/**/CLAUDE.md`, `**/.laiath/tmp/worktrees/**/AGENTS.md` and `**/.laiath/tmp/worktrees/**/.claude/rules/**`. Nothing is blocked: worktree files stay readable and editable.
- Why safe: a worktree lives under the primary checkout, so every session, including one started inside a worktree, loads the primary's CLAUDE.md, AGENTS.md and rules through the ancestor walk; the worktree copies are redundant. The exclude also removes the double load in a worktree session. Rejected: a per-developer `settings.local.json` (untracked) and a PreToolUse deny hook (it blocked all main-agent access to worktree files).
- Caveats: (a) a task that edits CLAUDE.md, AGENTS.md or rules inside its worktree must Read them explicitly, they are not attached as memory; (b) a checkout outside `.laiath/tmp/worktrees` is not covered; (c) whether Grep, Glob or Bash on a worktree path behave differently is unverified, no claim either way.

### D4 Parallel WPs in sub-worktrees
- Eligible only when the WPs' `## Files` are disjoint. `worktree_merge.py <slug> --check` needs `<n>` or `--all`; it compares the files in the committed sub-branch diffs (not the briefs' `## Files`), refuses a dirty parent and a sub branch with no commits (exit 3). Light WPs (scripts, hooks, docs, tests) are the target; GPU validation and heavy `cargo` builds stay on L1 after the merge.
- Flow: `worktree_create.py <slug> --wp <n>` -> `implement` works there (`worktree_create.py` prints the `Worktree: <path>` line for the brief; nothing enforces it; the sub branch starts at the L1 branch HEAD, so uncommitted L1 changes are not in it; agents do not commit) -> main commits in the sub-worktree -> `worktree_merge.py <slug> <n>`.
- `worktree_merge.py` refuses a dirty sub-worktree, predicts conflicts with `git merge-tree --write-tree`, merges `--no-ff` into `feat/<slug>`, and on conflict aborts cleanly and lists the files; a resolver (`debug` or `implement` brief) resolves on L1 with `--keep-conflicts`. `--update` merges the parent into a sub-worktree before its merge (ignored under `--check`); with `--keep-conflicts` the conflicted files stay in the sub-worktree.
- After every merge the Build+ULT stage runs on L1: verification is of the merged result. `--all` merges in WP-number order, not brief order. WP item completion is recorded at report time, before the merge, so tier0 must not start until every sub-worktree is merged.
- After a verified merge: `worktree_finish.py <slug> --wp <n> --remove` (the sub branch is deleted only once merged; `--wp --remove` does not salvage per-worktree state).

### D5 Destroy versus purge
- Destroy (`worktree_finish.py <slug> --remove`, no approval): gates (clean tree, commits pushed (L1 checks pushed only; the merged check applies to `--wp`) or `--allow-unpushed`, tasks is the symlink, no live sub-worktrees); salvage per-worktree state to `<primary>/.laiath/tasks/<task>/worktree-archive/<slug>/` with `MANIFEST.json`; unlink the tasks symlink first; `git worktree remove`. Keeps the branch, the task dirs and the archive; `meta.worktree` gains `removed_at`.
- Purge (`--purge --approval <d-id>`): deletes the archive, and with flags the branch and the task dir. Requires an escalated authorization record (`decide.py`, subject "May I delete ..." naming the slug) the user answered. Missing record: exit 3. `worktree_finish.py:209` requires `resolved_by == user` on the record, so a headless run cannot purge. `--plan` is a dry run. Default is always keep. Artifacts are cleaned up only after user approval.
- Never `rm -rf <worktree>/.laiath/tasks/` (trailing slash follows the link into the primary).

### D6 Per-session state, epics and resume
- State keyed by sid, not shared: `.entries/<sid>.jsonl`, `.audit-loop-state` and `.ralph-state` per sid (a write sweeps per-sid state files and their `.tmp` files older than 24 h, never the current one), hook-error log. No fallback to "newest entries file of any session".
- An epic (parent plus stage children) runs in ONE worktree on ONE branch end to end; stages are sequential and rewrite the session's own pointer. Sub-worktrees apply to WPs inside a stage, never across stages. Epic stage base and exit commits chain on `HEAD` of that worktree.
- Resume from another conversation: new sid, no pointer, explicit `task.py resume`/`start` rebinds; the task's `meta.worktree` says where the code is; if the worktree was removed the branch still exists and `worktree_create.py` recreates it.

### D7 Claim gate bypass is per session
- A `.laiath/.claim-gates-off` line is `<slice>:<expiry>[:<sid>]`. A bound line applies only to its sid; unbound and two-field lines are checkout-wide. `claim_funnel.py flag` binds to the current sid; `--all-sessions` writes an unbound line. The 4-hour cap and user-only writers are unchanged. `.claim-audit-mode` stays checkout-wide and user-only.

### D8 Rules of conduct that follow from the design
1. Main (the orchestrator) never edits code on L0 and never commits to `main`; code edits happen in the task's worktree by the owning subagent.
2. Before any work, bind the session to its task; before any code edit, be in (or edit by path inside) the task's worktree. A task of type research or a docs-only task still works from a worktree when it commits files.
3. Ignore pointers, ledgers and artifacts of other tasks; they are out of scope for the current task.
4. The git stash stack is shared by all worktrees: no bare `git stash`/`pop`; use a WIP commit.
5. Push only your own `feat/<slug>` or `wp/<slug>/<n>` branch and open a PR without asking (D10); a merge into a shared branch stays with a person; purge needs the recorded user approval.
6. An agent that resumes or is handed a task reads `meta.worktree` first.

### D9 Commits are history evidence (decision `d-ti-commit-provenance`, T1, pipeline `pr-commit-provenance`)
1. Who and when: only main commits (subagents never do), on `feat/<slug>` in its worktree, one commit per cluster: a stage, a verified fix, a finding group or a test-fix group. Each commit is a unit that can be reviewed and rolled back alone. Messages use `type(scope): description` and avoid the words Deviation, Follow-up and TODO unless they carry a `#NN` reference (`post-merge-followup-check.py`).
2. Sub-worktrees merge into the parent with `--no-ff` (`worktree_merge.py`); the PR lands on the base as a merge commit, never a squash, so every cluster SHA stays reachable.
3. Evidence names its commit: a check verdict, a repo-ult record, a decision revisit note and a subtask `evidence` line cite the SHA they were produced at. Validation case records are content-keyed and need no re-pointing.
4. Rewrite rule: rebase or amend only while the branch is unpushed and before any evidence cites the SHAs; WIP commits are folded or dropped before the first push and are never pushed. After a pre-merge rebase main runs `task.py set-base-commit` and records an old-to-new SHA map in the task dir; SHA-keyed verdicts and repo-ult records are re-produced at the new HEAD. A force-push of a branch that carries evidence is not allowed.
5. Rollback is `git revert <sha>` (`-m 1` for a merge) made by main as a new commit; history is never reset. The revert commit names the reverted SHA and the ledger row or finding id.
6. Enforcement today is prose plus the existing lints; a hook that denies amend, reset --hard, force-push and rebase -i on evidence-cited commits needs an index of cited SHAs that does not exist, so it is a known gap (below), not a rule that something enforces.

### D10 In-workflow git and gh actions run without asking (user decision, stated in the session)
1. Free, interactive and headless alike, as workflow steps with one row in the approvals record: a local commit (D9), a non-force `git push` of the task's own `feat/<slug>` or `wp/<slug>/<n>` branch, and `gh pr create` from that branch against the configured base (`<base-remote>/<base-branch>`). No question to the user and no pause.
2. Still a person's decision: merging into a protected branch (`main`, the base), a squash or rebase merge (D9.2), `gh release` and publish commands, any force-push, credentials and secrets. Headless runs report these as blocked work; they are not approved by the run.
3. A force-push is refused on a branch whose commits any evidence cites (`sha_index.py`, D9.3-4); a branch with no cited SHA may be force-pushed only with `--force-with-lease` after a rebase recorded in the SHA map.
4. Never `main`: every push and PR names the feature branch; the hook denies a push whose source or target is `main` or the base branch.
5. Git aliases are allowed in headless runs (user decision): task execution proceeding without a human is the top priority, so the guard does not resolve aliases and no alias deny rule is added. D10.2 stays an instruction for the agent; an alias is not a way to approve what D10.2 reserves.

## Other worktree kinds outside L0-L2
- `baseline_worktree.py`: a detached scratch worktree for baseline runs. `pr_fix.py`: a `laiath-review/pr-*` branch. `task-force`: `task-force/*` scratch branches.

## Known gaps at the time of writing (confirmed against code by the sweeps)
- `common/paths.py` `get_repo_root` still walks up to the nearest `.laiath` dir (no primary/worktree split).
- Epic "one worktree, one branch" is a convention, not enforced.
- `CARGO_TARGET_DIR` is not shared automatically between worktrees (export one dir by hand, see below).
- The live two-session trial ran as a substitute (real hook scripts and `task.py` as separate processes, three session ids, concurrent; all assertions passed); no real `claude -p` pair was run.
- No guard against a raw `rm` of task dirs.
- Headless guard limits, accepted: the guard is a best-effort text check, not a sandbox. Git aliases (`git -c alias.x=...`, `git config` aliases) are allowed in headless runs by user decision (D10.5): uninterrupted task execution has priority and no alias deny rule is planned. Other unchecked forms: `gh api -X PUT .../merge`, a `remote.<name>.push` config, `git -C <dir>` (the branch is read in the hook cwd) and a detached HEAD (a bare `git push` is not checked); these are not endorsed (the merge, release and force-push rules of D10.2 still bind the agent as instructions) and are closed only by server-side branch protection.
- `AUTH_ACTION_NOUNS` (C6 noun list in `_option_pipeline.py`) is unchanged, so a bare "May I push?" question still passes the C6 check; the D10 meaning (own-branch push is free) is stated in the conduct text and `CLAUDE.md`, not enforced there.
- Flaky hook tests seen while a detached validation job is live: `test_verdict_corpus.py`, `claim_audit/test_claim_ledger_io.py` (pass on re-run; cause not proven).
- No hook guards history rewrites (amend, reset --hard, force-push, rebase -i) and no index of evidence-cited SHAs exists; `headless-goal-guard.py` denies a force-push, a push to main or base, every `gh pr merge` form, release and publish (rule ids in `test_headless_goal_guard.py`); a headless run reports them as blocked work; `subtask-autoclose.py` writes its evidence line with a transcript path and no commit SHA unless a check record exists; the old-to-new SHA map after a rebase has no tool (D9).

Fixed: `pr_fix._branch_free` defaults to the `worktree.yaml` base remote; `task.py archive` makes no commit on `main`/the base branch or through the tasks symlink; `task_base.checkout_root` (used by `check_verdict.py`, `baseline_worktree.py`, `pr_review.py`) no longer follows the tasks symlink to the primary; `task_base` compares against the configured base branch.

Also fixed: the harness monitor resolves session-bound tasks (`.sessions/*.task`) without a sid; `audit-loop-enforcer`/`ralph-loop` sweep stale per-sid state; `record_worktree`/`mark_removed` write `task.json` atomically and remove the temp file on failure; `worktree_finish --remove` restores the `.venv`/tasks links on any exception after the unlink; `epic.py` pushes to the `worktree.yaml` base remote (`_pr_base`); `kill_switch_write` sanitises a raw sid, `kill-switch-notice` parses 3-field bound lines with the reader's sid rule, and `claim_funnel._current_session` / `kill_switch_eval` accept env `SESSION_ID` (the claim hooks already pass `sid=payload_sid(payload)`).

## Running tests and builds in a worktree

The worktree base (`<base-remote>/<base-branch>`) can lag local `main`; `git rev-list --count <base>..main` in the primary shows by how much. A script that exists only on local `main` is run from the primary checkout.
- `.venv` is symlinked to the primary's by `worktree_create.py` (skipped when the primary has none; a real dir is never replaced; `worktree_finish.py --remove` unlinks the link only). Re-running `worktree_create.py` re-copies missing per-developer files.
- `laiath/target` is not shared per worktree: `worktree_create.py` points every worktree at one cargo target dir, `<primary>/.laiath/tmp/cargo-target`, so repo-ult cargo stages do not rebuild per worktree. The sharing is intentional: cargo takes a blocking lock on the target dir, so concurrent builds from different worktrees serialise, and mixed features or toolchains invalidate fingerprints. Set `CARGO_TARGET_DIR` to a per-worktree dir to opt out (layout: `docs/harness/tmp-cache-layout.md`).

## Previous design (what this replaces; the sweep looks for it)
- One shared `.laiath/.current-task` per checkout, read and written by every session, hooks and script alike; a new session inherited it, a startup or clear removed it.
- Global single-object state `.audit-loop-state.json`, `.ralph-state.json`; entries fell back to the newest `.entries` file of any session.
- Code changes made directly in the primary checkout on `main` or a long-lived local branch, committed to `main`, with `origin/main` as base; no per-task branch, no worktree tooling; worktree mentioned only as "No git worktree" for debug/task-force or as a stale `worktree.yaml`.
- Task artifacts, ledgers and scratch implicitly co-located with the code checkout and cleaned with it; nothing separated durable records from the code tree; no destroy/purge distinction.
- Parallel work by several agents editing the same tree; no sub-worktree, no merge-with-conflict-check step.
- Epics and resumed sessions relying on the shared pointer to find "the" current task.
- Text that said "AI must not commit, human commits" and bare commit/PR steps with no worktree; the one-commit-after-the-last-WP flow with no parallel-sub-worktree exception; `--since origin/main` for telemetry (now the `worktree.yaml` base); `git add . && git commit` in docs without a worktree/session-pointer qualifier; `git worktree remove` alone as the removal step (skips salvage and the symlink unlink); "shared tree, never git stash" without the shared-stash reason.
