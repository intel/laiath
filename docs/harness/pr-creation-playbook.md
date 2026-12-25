# Pull request creation playbook

`<base-remote>`, `<base-branch>` and `<upstream-slug>` are resolved by `python3 .laiath/scripts/laiath_resolve.py show` (base remote and branch) and `gh repo view` (the `owner/name` slug of the base remote's URL); see `docs/harness/open-source-parity-playbook.md`.

> How an agent opens or updates a pull request against `<base-remote>/<base-branch>` for a task's own `feat/<slug>` branch. Own-branch push and PR create need no approval; merge, release, force-push and protected-branch push stay with a person (`docs/architecture/task-isolation-worktree.md`, section on in-workflow git actions). `/laiath:pr-review` is a different thing: it reviews someone else's PR.

## 1. Preconditions

1. Work is committed as clusters on `feat/<slug>` (one commit per stage or verified fix); `git status` is clean.
2. The branch is rebased on the latest `<base-remote>/<base-branch>` (`git fetch <base-remote>`); never target or touch `main`.
3. Changed-file tests are green, or each failure is a named base failure verified on `<base-remote>/<base-branch>`.
4. `python .laiath/scripts/ref_lint.py` (see `docs/harness/self-contained-references.md`) reports no new hit in the diff, commit messages or the drafted body.
5. Push with `git push -u origin feat/<slug>` (non-force). Updating an open PR is a plain push of the same branch; the PR follows.

## 2. Content of the description

Write for a reader who has only the PR page and the repository.

| Section | Content |
|---|---|
| Title | `type(scope): what changed`, under 72 characters, words only |
| Why | the problem in the user's or maintainer's terms, one short paragraph, with issue numbers if any |
| What changed | grouped by area, each group names the files or modules and the behaviour change; list new env vars, flags, files and removed behaviour |
| Design | a link to a tracked design doc (`docs/...md`) and the two or three decisions that a reviewer could disagree with, each stated in a sentence |
| Verification | exact commands run and their result; known failures on base, named and marked as pre-existing; what was not run and why |
| Risk and rollback | what could break, how to revert (`git revert <merge commit>`), migration steps for developers |
| Out of scope | items deliberately left open, as plain sentences |

Do not include task-local ids (decision, gap, entry, subtask, claim, work-package ids), paths of untracked task directories, session ids, personal paths or credentials. Do not quote the plan; say the result.

## 3. Steps

1. Draft title and body in `.laiath/tmp/pr-<slug>.md` (never `/tmp`).
2. Run the reference check on the draft and on `git log <base-remote>/<base-branch>..HEAD`.
3. `gh pr create -R <upstream-slug> --base <base-branch> --head <fork>:feat/<slug> --title "<title>" --body-file .laiath/tmp/pr-<slug>.md`. For an existing PR use `gh pr edit <n> -R ... --body-file ...`. Run gh from the task worktree; its warning "N uncommitted changes" counts the untracked per-developer entries of that checkout (`.laiath/tasks` symlink, `.venv`, `.laiath/.cargo-target`) and is harmless.
4. Verify with `gh pr view <n> --json headRefOid,title,body`: the head SHA equals `git rev-parse HEAD`.
5. After each later push, re-read the body against the diff; update "What changed" and "Verification" so they describe the head, not an earlier state.
6. Never `gh pr merge`; report the PR URL and state it is ready for a person to merge.
