---
type: reference
---

# Prompt: Review an External Pull Request (`pr-review`)

**Use when:** Independently reviewing an external contributor's pull request before merge — verifying every PR claim, checking architectural invariants (`RV-1`..`RV-17`), measuring head-vs-base regressions across every reachable model/feature, and optionally auto-fixing real defects in up to 2 `R7` rounds.  
**Pipeline:** Fixed review pipeline `R0` → `R0b` → `R1` → `R1b` → `R2` \|\| `R3` → `R4` → `R5` → `R6` → `R7` (on `FAIL`).  
**Hardware needed:** Target Intel GPU for `R4` head-vs-base execution (CPU-only static review ends `FAIL unproven` because runtime claims cannot be proven).  
**Typical artifacts:** `scope/pr-scope.json`, `scope/reach.json`, `impact.json`, `check-findings.md`, `diagnosis/*.md`, `report-redteam.md`, `review-score.json`, `review-report.md`.

---

## What the harness will run

```text
task.py create "<title>" --type pr-review --pr <PR number or URL>
  │
  ├─▶ R0 / R0b Intake & Preflight ──▶ creates detached review worktree at PR head
  │                                   asks ONE batched preflight question if needed
  │                                   (run-confirm, model/gguf/config source, target-box, fix-publish)
  ├─▶ R1 / R1b Scope & Impact     ──▶ quotes PR claims verbatim + scans crate/model/feature reach
  ├─▶ R2 Tests || R3 Static       ──▶ designs claim & regression parity cases || RV-1..RV-17 scan
  ├─▶ R4 Run & Parity             ──▶ repo-ult + head-vs-base regression & claim cases
  │                                   (review worktree stays read-only; FAIL -> debug DIAGNOSE-ONLY)
  ├─▶ R5 Red-Team                 ──▶ challenges missed reach, weak tests, or score inflation
  ├─▶ R6 Score & Report           ──▶ computes C (>=70), T (>=80), R (=100), F (>=80) -> PASS or FAIL
  │                                   writes review-score.json + review-report.md (REVIEW-VERDICT)
  └─▶ R7 Fix Round (on FAIL, <= 2 rounds):
        debug patches real defects in a separate fix worktree -> pr_fix.py commit -> advance
        -> re-runs R1b, R3, R4, R5, R6 at the fix head
        -> on post-fix PASS + your `fix-publish` approval: pr_fix.py publish pushes / opens follow-up PR
```

> **Notes:**
> - `R1`–`R6` never modify PR code (detached read-only worktree). A PR that edits harness/grader files fails automatically (`harness-touched`).
> - Only `pr_fix.py publish` pushes or comments on GitHub, and only after a post-fix `PASS` with your recorded `fix-publish` authorization; otherwise the local fix branch stays local and is listed in `review-report.md`.

---

## Copy-and-fill template

Fill in the `{{BLANKS}}` and paste everything between the dashed lines into Claude Code. (Including `RUN-CONFIRM:` and `FIX-PUBLISH:` up front lets `R0b` record them automatically without pausing to ask.)

```text
--- copy from here ---
Task type: pr-review

Review PR #{{PR NUMBER OR FULL URL}} using `/laiath:pr-review` (stages R0..R7) until `review-score.json` and `review-report.md` exist and end with the `REVIEW-VERDICT` line.

Model source(s):
- {{HUGGING FACE URL OR LOCAL GGUF PATH FOR THE MODEL(S) THE PR TOUCHES}}

Target box: {{local Intel GPU (Panther Lake / Arc Pro B70) or remote box name}}

RUN-CONFIRM: I approve building and running PR #{{PR NUMBER}}'s code on the target box inside the isolated review worktree.
Fix & publish preference: {{choose one:
  - "Run up to 2 R7 fix rounds on FAIL, keep fixes local, do not push to GitHub."
  - "FIX-PUBLISH: I authorize publishing R7 fix commits / follow-up PR if the post-fix review reaches PASS."
}}
--- copy to here ---
```

---

## Filled-in example

```text
Task type: pr-review

Review PR #123 ("fix(gemma4): reuse the SWA window of the previous turn tip (KV hit rate); drop thinking-off thought block") using `/laiath:pr-review` (stages R0..R7) until `review-score.json` and `review-report.md` exist and end with the `REVIEW-VERDICT` line.

Model source(s):
- `https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF` (`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`)

Target box: Local Intel Arc Pro B70 (Linux)

RUN-CONFIRM: I approve building and running PR #123's code in the isolated review worktree against the pinned merge-base.
Fix & publish preference: Run up to 2 R7 fix rounds on defects found at R6, commit fixes in the separate fix worktree via `pr_fix.py commit`, and re-score; keep the local fix branch without pushing to GitHub.
```

---

## Check it yourself when done

- Read the final report and exact verdict line:
  ```bash
  tail -n 25 .laiath/tasks/<task>/review-report.md
  ```
- Verify the scored JSON matches the reviewed head commit:
  ```bash
  python .laiath/scripts/review_score.py .laiath/tasks/<task> --check
  ```

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
