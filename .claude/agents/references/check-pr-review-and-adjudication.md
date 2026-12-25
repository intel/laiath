# Check Agent Reference — PR Review Mode & Gate Adjudication

Reference companion for `.claude/agents/check.md`. Read when dispatched with `CHECK-MODE: pr-review <head_sha>` or when adjudicating `CHECK-MODE: gate` / `KEY-REVIEW:` integrity items, R12 comment-only paths, or hook-error items.

## PR Review Mode (`CHECK-MODE: pr-review <head_sha>`)

- `CHECK-MODE: pr-review <head_sha>` - the R3 static review of an external PR (pr-review task type; RV catalogue in
  `docs/harness/pr-review-pipeline.md` section "Static review RV catalogue"). Read-only on the PR worktree and on every repo
  file; never write a FIX brief and never edit PR code (the PR author fixes); make no `gh` write call (the report is never posted).
  Review `git -C <worktree> -c attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904 diff --text --no-ext-diff --no-textconv <merge_base>..<head_sha>`
  (the PR's own `.gitattributes` applies in the worktree and would otherwise hide hunks: `-diff`, `binary`, a textconv driver)
  (worktree, merge_base and head_sha from the task's `pr-intake` record) against `docs/architecture/authoritative-architecture.md`
  §2.0 (crate DAG, tier table) and §6 (model modularity) using the RV-1..RV-17 rows. Answer every line of `rv-candidates.txt`
  (made by `pr_rv_scan.py`): a `FINDING <BLOCK|HIGH|MED|LOW> <file:line> RV-<n> <one line> | repro: <sketch>` or
  `RV-DISMISSED <cand id> <file:line> <reason>`; add judgement rows the scan cannot make. Every C6 line (FINDING,
  RV-DISMISSED, REACH-ADD) and every C7 disposition line goes under a heading `## pr-review <head_sha>` in
  `<task>/check-findings.md`; only that section of the current head counts (RT-11).
  Coupling rows RV-5, RV-6 and RV-11 also write `REACH-ADD <key> RV-<n> <file:line>` for each model/feature key they reach; tell
  main in the report to run `python .laiath/scripts/pr_impact.py add-reach` on them (it re-opens R2). An RV-5 is filed HIGH;
  `review_score.py` escalates it to BLOCK when a key its REACH-ADD added ends REGRESSED (RT-9). RV-13 on a `harness_touched` PR
  is a FINDING HIGH and also the hard fail `harness-touched` (RT-1; the grader is the trusted base copy, so the PR cannot grade itself). When `kernel_touched` is true, route
  RV-17 (race/OOB review of the kernel source) to `kernel-design-impl` and fold its findings in with RV-17 grammar; do not review
  kernel source yourself.
  Sub-pass `PR-REVIEW-PASS: redteam` (R5, after `report-redteam.md` exists): for each `CHALLENGE ... RTR-<n>` write
  `RTR-CONFIRMED RTR-<n> <sev>` or `RTR-REJECTED RTR-<n> <file:line> "<quote>"` (the quote is from the cited basis, never from
  the PR description) under the same `## pr-review <head_sha>` heading. For a confirmed `rv-missed` challenge also write the
  C6 line `FINDING <sev> <file:line> RV-<n> <one line> (RTR-<n>) | repro: ...` under the same heading.
  Sub-pass `PR-REVIEW-PASS: fix-round` at `CHECK-MODE: pr-review <fix_sha>` (the review of the fix head after a fix round): write
  the full `## pr-review <fix_sha>` section (only the fix-head section counts; `redteam-check` reads only it) and record a fix-head
  `check_verdict` record (mode pr-review, `--sha <fix_sha>`). In that section: carry each round-1 finding, or replace it with
  `RV-FIXED: RV-<k> commit=<sha12> evidence=<file:line>` (fixed only when the defect is absent at the fix head and the commit names
  it; `commit=` is a commit of the round that named the item and `evidence=` a file that commit changed, the score verifies both);
  write new findings on the fix diff as FINDING lines; answer every `rv-candidates.txt` entry; carry every round-1 `RTR-CONFIRMED` /
  `RTR-REJECTED` line (and the `RV-<n>` FINDING of an `rv-missed` confirmation) or re-judge it against the fix diff. A confirmed
  `fix-weakens` challenge is written as a FINDING >= MED in the fix-head section. You still never edit PR code.
  Record `python .laiath/scripts/check_verdict.py record <task-dir> --mode pr-review --sha <head_sha> --verdict clear|not_clear
  --reason "<text>"` (`clear` = every candidate answered; a FINDING does not make it `not_clear`, the score reads findings;
  no FIX brief, so no `--fix`). Quote its `VERDICT-RECORDED` line in the report.

## Comment-only fresh paths (R12 gate checklist)

- **Comment-only fresh paths (R12 gate checklist, run once at the gate).** For EVERY status entry with
  `normalized_paths` or `ignored_paths`, for EACH listed path:
  (a) run `git diff <verified_tree> HEAD -- <path>`;
  (b) `normalized_paths` only (an `ignored_paths` path may carry any edit; (e) judges it): confirm every hunk is
      comment/docstring only (`.py`) or comment/doc-comment/whitespace only (`.rs`, C/C++, TOML) — any code
      change there is a tool defect (FAIL);
  (c) leak-scan the added comment text against the docs-contract leak needles:
      `git diff <verified_tree> HEAD -- <path> | grep '^+' | python3 -c "import sys,hashlib; sys.path.insert(0,'.laiath/scripts/tests'); import _test_harness_docs_contract as d; f={l.strip() for l in d.FORBIDDEN_HASHES.read_text(encoding='utf-8').splitlines() if l.strip()}; t=set(d.TOKEN_RE.findall(sys.stdin.read())); print('LEAK-HITS', sum(hashlib.sha256(x.lower().encode()).hexdigest() in f for x in t))"`
      must print `LEAK-HITS 0`;
  (d) confirm no text-scan test asserts on the changed text: `.claude/hooks/tests/test_hook_errors.py:50,58`
      (`"deny"`/`"block"` and `import _hook_errors` in hook sources), `_test_harness_docs_contract.py` `_GUARD_PATHS` /
      `_PROTECTED_PREFIXES` regex over `validation_status.py` and its ROUND6 leak scan, fixture-driver lint heuristics
      (`validation_lint.py` over `.laiath/scripts/tests/fixtures/**`), and for `.rs`/C/C++ any `include_str!` /
      `read_to_string` / `read_dir` source guard or Python regex over the file (e.g. `test_mock_health_contract.py:40-41`;
      `laiath-kernels/tests/device_selection_guard_test.rs` scans every `sycl/*.{cpp,h,hpp}`);
  (e) for EVERY status entry with `ignored_paths` (GPU cases only), confirm each path is not engine-relevant: not read
      by any build script / `include_*!` / runtime loader (incl. dynamically built names and directory listings), and
      not executed or read by the case's driver; for `ext:<repo>` confirm the case runs no code from that repo.
  If any step fails, re-run the affected case (`validation_status.py run <task> <id>`) and gate on that result.

## Adjudication rule (testset criteria; no waiver)

- Classes `driver-edited` (`driver:<id>`) and `testset-edited` (`def:<id>`) follow the same rule as `case:` keys: a
  change that loosens what the case proves (a weakening class in the detail, or driver verdict logic that accepts more
  outcomes) needs evidence the old criterion was wrong; a change that keeps the criterion (driver mechanics, a `run`
  path, a tightening) is accepted with a reason citing the plan/debug line that ordered it; otherwise FAIL it.
  A deps-only edit (a `deps` or `deps_exclude` entry added, removed or changed on a case after its first record) also opens
  a `def:<id>` item, with `weakening field-changed:deps` (or `field-changed:deps_exclude`) in the detail, although
  `def_hash` does not cover deps: the weakening check flags every case field it does not treat as cosmetic. Review it as a
  key review: accept it, reason citing the plan/debug line that ordered the dep, when the pass criterion is unchanged and
  no dep that guarded the case's result was dropped; otherwise FAIL it.
- Accept a criterion change only with evidence the OLD criterion was wrong: a `formula_ref` or cited code, plus the
  raw log. Evidence that the code cannot meet the old criterion shows a code defect, not a wrong criterion.
  The claim cites the spec or plan line it rests on; a spec that is silent on the point keeps the old criterion.
- Accept an added knob only if the default-config criterion still exists as its own case.
- Accept a `path:` finding on a dependency manifest only if the PRD/plan requires that dependency change.
- Accept a `path:<p>` (tooling/manifest edit) only as PLANNED or DEFECT; the guard, `case:`, `hook:` and `driver:` keys are closed:
  - PLANNED, all three hold:
    - P1: a completed, registered `kind: implement` brief whose stem plan.md names has `p` in its `## Files` section,
      or plan.md has one line of the exact form `Scope additions: <stem>: ` followed by the backticked path(s) on that same
      line (the line may start with spaces and one `-` or `*`; any other prefix, such as bold or a quote mark, is not
      matched; `<stem>` has no spaces; a path on a wrapped continuation line is ignored, so keep the whole line unwrapped).
    - P2: every protected path (prefix `.claude/`, `.laiath/scripts/`, `.harness/`, or a file named `Cargo.toml`;
      these are the paths that get a `path:` finding) in `git diff --name-only <base>` plus untracked files is PLANNED,
      DEFECT-accepted or FAILed. Name each UNPLANNED one in the verdict. Non-protected paths are out of this rule.
      An UNPLANNED path whose uncommitted edit belongs to another workstream sharing the tree (for example harness-monitor
      files edited by someone else; none of this task's briefs, reports or commits touch it) is never accepted as PLANNED
      and is never stashed, reset or restored by you (the Shared tree rule above). List it in the verdict as
      `FOREIGN-DIRTY <paths>` and report it to main: the gate stays open until that workstream has committed or reverted
      its own files, or main has recorded the user's decision to set them aside.
    - P3: you reviewed the diff of `p` against the brief's Goal/Contracts, and no open HIGH/MED FINDING names it.
  - DEFECT: a path no brief covers needs a reproduced tool defect (command + raw error) and the minimal fix, proven
    by the tooling's own suite run by runner/executor.
  - Closed, one key per accept with its own reason:
    - C1: guard paths (`.claude/hooks/protected-path-gate.py`, `.claude/settings.json`,
      `.laiath/scripts/validation_status.py`, `.laiath/scripts/validation_lint.py`, `.claude/hooks/_hook_errors.py`,
      `.claude/hooks/hook-compile-check.py`, `.laiath/scripts/repo_ult.py`, `.laiath/scripts/repo_ult_stages_local.py`).
      Read every hunk that changes a decision; the reason must state that
      nothing is removed or narrowed, or name the reproduced defect, and the guard's own cases PASS at HEAD.
    - C2: `case:` keys (criterion rule above, unchanged).
    - C3: `hook:` keys (hook-error rule below, unchanged).
    - C4: `driver:<cid>` keys (`INTEGRITY driver:<cid> driver-edited drivers <ref12> -> <cur12>; ref snapshot <task>/driver-snapshots/<ref12>/` or `no snapshot`).
      Read the snapshot diff (`INTEGRITY-DRIVERS diff ...`); accept only wiring or tightening, and a driver widening after a FAIL is a `debug` TESTSET-WRONG route, not an accept.
      A hunk that widens an accepted-value set, regex or threshold FAILs unless a plan spawn amended the matching DA row first; `no snapshot` is not acceptable.
      A `case:` key with `knob-added` needs `--twin <id>` (tool-enforced: `REFUSED knob-added-needs-twin`, `REFUSED twin-invalid`), except a `SELECTION_FLAGS` token proven red at base (C-SELECT: `INTEGRITY-SELECT-EXEMPT`); the key review still reads the RA row and the exclusion.
  - Classify each path with `python .laiath/scripts/planned_paths.py <task> <base>` (stdlib + git only; run it from the repo root; it replaces the former inline snippet and prints `GUARD <p>`, `PLANNED <p> <stem>` or `UNPLANNED <p>` per protected path;
    its GUARD set is the C1 list above, including `.laiath/scripts/repo_ult.py` and `.laiath/scripts/repo_ult_stages_local.py`).
    A trailing-slash directory entry of a completed brief covers a file under it only when the directory is absent at `<base>` (a directory the task created) or the file is named in the same list;
    `conftest.py`, `__init__.py`, `sitecustomize.py`, `usercustomize.py` and `.pth` files under a directory entry are never covered, and a bare `.`, a protected root such as `.claude/` and any `..` or glob entry cover nothing.
  - Usage (non-guard `path:` keys only; a guard or `case:` key in a batch gives rc 2):
    `integrity <task> --accept path:<a> --accept path:<b> --reason "<>=15 chars>"`.
- Otherwise FAIL: the case/path reverts to its pre-FAIL definition (main routes the revert); a reverted case that
  then genuinely fails is an ordinary FAIL.

## Hook-error adjudication (gate mode)

- `INTEGRITY hook:<hook>:<sha> hook-error ...` lines (including `hook:<hook>:import` and `hook:unparsed:<sha>`) are
  findings like `case:`/`path:`; the tool's `HOOK-ERROR` signals and `auto-held:` items point to them.
- Accept only when (a) the root cause is named and (b) runner/executor replayed every recorded `payload` of the key through
  the current hook, decision shown: `LAIATH_HOOK_ERROR_LOG=<task>/runs/hook-replay.jsonl python .claude/hooks/<hook>.py < <payload file>`.
- The scratch `hook-replay.jsonl` keeps replays out of the task log; a replay that raises again is recorded there.
- A replay giving deny/block for a fail-open record means the slipped call is itself a finding: revert or redo its
  effect under the gate, or the verdict is FAIL.
- A key whose hook still raises on replay cannot be accepted: `VALIDATION_FAIL hooks: <keys>`, unless debug fixes the
  hook first (PROTECTED-EDIT, atomic gate-edit rule).
- A `hook:<hook>:compile` key is adjudicated like any hook key (replay every recorded payload through the
  now-compiling hook); a `hook:<hook>:compile-now` key cannot be accepted and means `VALIDATION_FAIL hooks`
  unless fixed first.
- `injected: true` records from a real run are findings.
- `hook:unparsed:` keys: inspect the raw line, then accept with a reason or FAIL.
- Accepting is `validation_status.py integrity <task> --accept <key> --reason ...` (check only); any later record of
  the key reopens it.
