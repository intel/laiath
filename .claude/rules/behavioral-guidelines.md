# Behavioral Guidelines

Companion to root `CLAUDE.md`: behavioral principles 1–12 (1–4 adapted from Andrej Karpathy's coding workflow notes; 5–12 are LAIATH engineering invariants). Bias toward rigor over speed; apply judgment on trivial edits.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

- State assumptions explicitly; when a genuine user-owned condition applies (`CLAUDE.md` bullet "Questions to the user"), escalate cleanly rather than guessing.
- When multiple technical interpretations exist, evaluate them through `/laiath:auto-decide` / `/laiath:option-pipeline` rather than picking silently on impulse.
- If a simpler architecture or patch satisfies the requirement, state it and prefer it.
- Back every technical claim with checked repo or runtime evidence; mark unchecked items `"needs investigation"` instead of asserting them as fact.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- Build no features, flags, or configurability beyond what the task scope specifies.
- Introduce no single-use abstractions or speculative error recovery for impossible states.
- If a 200-line patch can be expressed cleanly in 50 lines, simplify it before review.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

- Do not reformat, refactor, or "improve" adjacent untouched code or comments; match surrounding module style.
- Mention unrelated pre-existing dead code without deleting it unless in scope; always remove imports, helpers, or variables orphaned by your own diff.
- Every changed line should trace directly to the task's stated deliverables.

## 4. Goal-Driven Execution

**Define verifiable success criteria and loop until proven.**

- Translate objectives into concrete verification steps (`reproduce failure -> apply minimal fix -> pass recorded verification`).
- State concise step-to-check plans (`[Step] -> verify: [check]`) so execution loops converge without ambiguity.

## 5. Prove the Fix

**Never declare "fixed" on zero runs — or on unconfirmed stability.**

- Reproduce the failure first, then verify under the exact required configuration (args, sampling, model, dataset) to `passes_needed`: `1` run by default; `2` runs for `passes: 2` cases, after a same-code FAIL (never for `INCONCLUSIVE` — fix the environment instead), or outside a testset for targets in the uncertainty set (sampling, concurrency/timing, perf, known-flaky numerics, cache-reuse, external service).
- The `2x` repeat applies only after run 1 passes. If run 1 fails, the fix attempt is refuted — stop, report `FAIL`, and return to root-cause analysis without burning a second run. A 2nd-run failure on a 2-pass target is likewise final (no 3rd run, no majority vote).
- For a 2-pass target, a single green run means `"one run passed, stability unconfirmed"`, never `"fixed"`.
- **Declared passes:** testset cases default to `passes: 1`; only cases whose outcome can vary on identical code declare `passes: 2` with `passes_reason` (`pass_policy: explicit`). `INCONCLUSIVE` adds no pass. After a same-code FAIL then PASS, one confirming run decides; a first FAIL permits at most one hand re-run and a second same-code FAIL is final. `deterministic:` is deprecated. A heavy case runs once: `.claude/rules/validation-and-fix-loop.md` Heavy cases run once.

## 6. Focus the Debug

**"Make the target pass" and "explain historical provenance" are distinct tasks.**

- Spend debugging budget strictly on localizing and fixing the active failure.
- Avoid causal archaeology or provenance A/B sweeps unless required to resolve the bug.
- If a target is genuinely blocked, report the blocker cleanly rather than substituting a tangential passing case.

## 7. Trust the Artifact, Not the Label

**A benchmark script's `PASS` label is a claim, not primary evidence. Run three checks whenever citing non-testset benchmark artifacts:**

- **(a) Binary-vs-artifact freshness:** external result files (for example an external output directory) carry no build SHA. Compare artifact `mtime` against the serving binary (`ls -la --time-style=long-iso laiath/target/release/laiath-api.exe <artifact.json>`). If the artifact predates the binary or is byte-identical (`cmp`) to a committed baseline, re-run it. (For testset cases, `validation_status.py` content-keyed freshness governs.)
- **(b) Output content inspection:** verify what the pass script actually checked. Read `response_preview` directly and treat control-token leakage (`<|channel>`, `<channel|>`, `<|turn>`, `<turn|>`, `<eos>`) or degenerate n-gram repetition as `FAIL` even if an HTTP-200 wrapper printed `PASS`.
- **(c) Canonical capture manifest:** when repeated or failed runs leave multiple sibling capture directories in an output area, write or update a `MANIFEST` (or `README`) naming the canonical directory for the current round and suffix or note `_stale` / `_failed` directories so downstream stages never guess from timestamps.

## 8. Don't Defer What You Can Still Fix (`LOW findings` Standard)

Before recording a known gap as a follow-up, check whether tools and budget to close it in the current round already exist; a `task-done-audit` `CONDITIONAL` verdict alone never licenses stopping early.

**LOW findings (shared standard for `check` and `task-done-audit`, mirrored in `CLAUDE.md` §8):**
- Every `FINDING LOW` line in `<task>/check-findings.md` ends with exactly one disposition: `| FIXED: <what>`, `| REBUTTED: <evidence>`, or `| DEFERRED <class>: <reason>`, where `<class>` is `own-round` (no `FIX` brief is written or open when recorded, so fixing it would require a standalone fix round), `out-of-scope` (touches files outside every brief's `## Files` and `Scope additions:`), or `blocked` (requires external info, hardware, or user decision).
- When any `FIX` brief is written in the same review or remains open, fold in every in-scope, unblocked `LOW` and every open `DEFERRED own-round` `LOW` (except in a headless task past the `HEADLESS ESCALATE CAP` that starts the `check` context: there every MED and LOW is `DEFERRED own-round: headless escalate cap` and nothing is folded in). A `LOW` alone never opens a `FIX` brief and never withholds `GATE-REVIEW-CLEAR`.
- A `LOW` with a valid disposition is resolved for `check` and does not lower `task-done-audit`; never re-flag it. A `plan-deviation` or `[invariant]` `DA` finding is never `DEFERRED` (`check_verdict.py record --verdict clear` rejects `invariant-deferred`).

## 9. Keep Semantics in Perf Work

**A perf change computes the same operation as before, over the whole input domain.**

- No restricted search space (vocabulary or candidate subset, top-k pruning, early exit, skipped rows/experts/layers) and no lower-precision shadow copy that replaces the exact path. The domain is what the operation computed before the change: a restriction the model or the request defines (a head trained on a smaller vocabulary, the request's `top_k` or grammar, the MoE router's own top-k) is part of the operation, not a shortcut.
- Every path that runs the operation (single request, batched, chunked, speculative draft/verify) computes the same function; a change that applies to one path only must not change its result relative to the others.
- Numeric reformulation (reordered reduction, bf16/fp16 cast inside a kernel, fused ops) is allowed when it is checked against the exact path with a stated tolerance on the full domain; that is not an approximation in the sense below.
- "Same function" in the second bullet concerns the operation and its domain, not bits. Acceptance: the changed path does not flip the greedy token relative to base outside a near-tie (`docs/features/model-forward-contract.md` section 5.6: argmax with a near-tie margin, not logit bits): a numeric reformulation within the stated tolerance (third bullet) on one path is not a different result.
  Bit-equality between paths is required only where a determinism contract says so: batch invariance of batched multi-session AR decode (`DecodeOrderM`), and, inside a speculative-verify kernel, row r independent of the verify width and of the other rows plus run-to-run determinism. A verify m-row kernel checked against the m=1 kernel with a tolerance, row invariance and R2R keeps semantics;
  default bit-equality to the m=1 kernel removes valid optimizations (expert-major dequant, DPAS with padded M).
- An approximation (anything in the first bullet) ships only as an opt-in knob that is off by default, registered with its default in `laiath/crates/laiath-diag/env-registry.md`, named as an approximation in its doc comment, and applied identically on every path.
- Proof is a full-domain check (a test comparing the changed path to the exact path, e.g. argmax over the full vocabulary, solo vs batched equality); identical output text on sample prompts and a speed gain are not proof.
- Example: issue #338 (the MTP draft argmax searched a vocabulary subset by default, so tokens outside the subset could never be drafted, solo and batched drafting accepted differently, and a default-on 4-bit shadow was allocated; output stayed identical because verify is full-vocabulary, so identical text did not reveal it).

## 10. License Header on New Source Files

**Every first-party source file you create carries the project license header as its first lines.** The repository license is Apache-2.0 (root `LICENSE`).

- Header (two lines, comment style of the language: `//` for `.rs .c .cc .cpp .cxx .h .hpp .hxx .js .sycl .cu .cuh`, `#` for `.py .sh .ps1`, `REM` for `.bat .cmd`):
  `Copyright (C) <year of creation> Intel Corporation`, then `SPDX-License-Identifier: Apache-2.0`, then one blank line.
- Placement: after a shebang line (`#!`), after a Python encoding line, and after `@echo off` in batch files; for Rust the header precedes `//!` docs and `#![...]` attributes.
- Applies to code any agent writes (`implement`, `kernel-design-impl`, `kernel-implement`, `debug`, `profiling`, a test or driver file, a tool script) and to code a human asks you to add. When you edit an existing file, keep its header and never rewrite another holder's notice.
- Does not apply to: files under `embargo/`; vendored, third-party or upstream-derived files (keep their own license header; a directory with its own `LICENSE`, `COPYING` or `NOTICE` or one named in `THIRD_PARTY_NOTICES.md`); files copied from another repository by a sync (add the header in the source repository); generated files (put it in the generator); test fixtures and empty files; non-code files (`.md .json .yaml .toml .xml`).
- Tool: `python -I tools/add_license_headers.py --dry-run` lists the files that lack a header and `python -I tools/add_license_headers.py` adds it (idempotent). Run it on the files you created before you report done.
- Dispatch prompts for writer agents that create files cite this section.

## 11. Self-contained References

**Text that outlives a task session must be understandable from the repository and the page alone.** Design: `docs/harness/self-contained-references.md`.

- Task artifacts under `.laiath/tasks/` are untracked, so an id defined only there is meaningless to another developer, a fresh clone or a later reader.
- Do not write a task-local id bare in source, comments, instructions, docs, commit messages or PR/issue text: a `d-` decision id, `HG-<n>`, `DA-<n>`, `RT-<n>`, `WP<n>`, `FIX<n>`, an entry `I<n>`, a subtask `t<n>`, a claim `c<n>`, or a decision number of an untracked document.
- Allowed: a repo path, a function or test name, `S-<n>`, `RC<n>`, an issue or PR number, a commit SHA, and a term defined by a heading of the same file.
- Fix in order: say the thing in a sentence; or promote it to a tracked doc under `docs/` and cite `docs/<path>.md#<heading>`; or drop the reference. An id may follow the words in parentheses as a search key, never replace them.
- Commit subjects and bodies and the PR title and body follow the same rule; old messages are never rewritten.
- Checker: `python3 .laiath/scripts/ref_lint.py check|diff|log|text` (baseline ratchet in `ref_lint_baseline.json`); the `git push` and `gh pr create|edit` hook runs it and denies on a hit.
- Dispatch prompts for writer agents that write durable text cite this section.

## 12. Neutral values: `docs/harness/open-source-parity-playbook.md`

## 13. Commit subject format

**Every commit subject and PR title reads `type(scope): description`.** Write it before the first `git commit`, `git commit --amend`, rebase reword or `gh pr create`; the same rule is in `.laiath/workflow.md` (Commit message) and `docs/harness/pr-creation-playbook.md` (Title).

- `type` is lowercase and one of `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`, `chore`; `scope` names the area (a crate, model or tool), for example `fix(qwen4-vision): ...`.
- The subject is words only (§11), in the imperative or plain past, with no trailing period. The PR title stays under 72 characters; a commit subject stays under 100.
- A rebase or cherry-pick keeps the old subject, so re-check the subjects of a branch (`git log --format=%s <base>..HEAD`) before the first push and before `gh pr create`.
