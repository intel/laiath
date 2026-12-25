# R7 fix round

## R7 fix round

Entry: `review-score.json` at the current head has status FAIL and `pr-fix.json` rounds < 2 (bound: 2 rounds). R6 PASS means no R7 (`post-fix=0`). Every command lives in the trusted root; the review scripts stay read-only and `pr_fix.py` is the only writer and publisher.

1. `python .laiath/scripts/pr_fix.py open <task_rel>`: round 1 creates the fix worktree on branch `laiath-review/pr-<N>-<orig8>-r<k>` at the original PR head, writes `pr-fix.json` (state `open`, `grader_pin`) and the round's fix items (every defect, FINDING >= MED, failed claim case, REGRESSED key, ULT new failure, unproven reason; never `harness-touched`). With no fix item, or a round whose item ids equal the previous round's with no commit, it writes state `exhausted` and prints `REFUSED fix-no-progress`.
2. Dispatch `debug` per independent item group with prompt lines `PR-FIX: <task_rel> round=<n>` and `FIX-ITEMS: <ids>`, the raw evidence paths and the fix worktree path. `debug` edits only the fix worktree while `pr-fix.json` is open, never a grader path, and returns `PR-FIX-READY <ids> files=<paths>` or `PR-FIX-CANNOT <id> <reason>`. A SYCL kernel source root cause is `PR-FIX-CANNOT <id> kernel-source`: no kernel fix is written in a review and the item stays open.
3. `pr_fix.py commit <task_rel> --items <ids> --message <text>` stages the reported files and refuses with one `REFUSED <code>` line (nothing committed, the item stays open): `fix-grader`, `fix-outside`, `fix-kernel`, `fix-weakens-test`, `fix-deletes-cited`, `grader-changed`. The commit carries the trailer `Review-Fix-Of: PR #<N> round <n> items <ids>`.
4. `pr_fix.py advance <task_rel>`: re-runs intake at the fix head, re-pins `scope/pr-scope.json` to the fix head and carries `pr-run-confirm.json` as a `confirm` (source `fix-round`; a decline is never carried).
5. Re-review at the fix head (records of the original head never count):
   - R1b: `pr_impact.py scan <task_rel>` is mandatory; a new item key re-opens R2 for that key only.
   - R3: `check` with `CHECK-MODE: pr-review <fix_sha>` and `PR-REVIEW-PASS: fix-round`; its section carries every round-1 `RTR-*` disposition and answers every `rv-candidates.txt` entry, and lists fixed findings as `RV-FIXED: RV-<k> commit=<sha12> evidence=<file:line>`.
   - R4: every head case and the repo-ult record run again at the fix head (no `--stale`), order as R4 above.
   - R5: `red-team` re-runs at every fix head with `RED-TEAM-MODE: pr-review` and `PR-FIX-DIFF: <orig>..<fix>` (category `fix-weakens`); `check` dispositions it.
6. `review_score.py <task_rel>` at the fix head.
7. PASS -> publish (section "Posting"). FAIL with rounds left -> the next round from step 1. A fix head with any open item is FAIL `basis=open-after-fix`; at the bound the last line is `REVIEW-VERDICT FAIL REQUEST-CHANGES basis=open-after-fix ... open=<n>` and `pr-fix.json` is `exhausted`: never a silent PASS.
