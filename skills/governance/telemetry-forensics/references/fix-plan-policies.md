# Mandatory Fix-Plan Policies for Telemetry Remediation (`S-608`)

Every fix plan generated from a LAIATH telemetry audit (`/laiath:telemetry-audit` or `telemetry-forensics`) MUST satisfy all four policies below before any production file is edited. Normative references in this file point strictly to repository-internal contracts (`CLAUDE.md`, `.claude/hooks/README.md`, `docs/harness/option-pipeline-v2.md`, `.claude/hooks/claim_schema.json`).

---

## 1. Policy `P-IMPL` — Claim-Audit & Option-Pipeline Remediation Discipline

1. **Strict Priority Order:**
   - **P1:** User-visible hook stalls/ loops, credential/secret exposure hazards, and false hard blocks halting stage progress.
   - **P2:** Real hook/script `FAIL` defects and parser drops (`no-parse`, `error:subagent-stop-no-message`, silent release of unverified gates).
   - **P3:** Silent telemetry blind spots (sidechain compaction pollution, pipe-masked `is_error: false` failures, missing ledger fields).
   - **P4:** Instruction/conduct contradictions or omissions across `CLAUDE.md`, `_option_pipeline_conduct.json`, and `.claude/agents/*.md`.
   - **P5:** Regression tests, replay batteries, and documentation synchronization.
2. **Live Code Re-Read & Decision Recording:** Re-read every target symbol (`path:start-end`) before proposing edits. Record non-trivial design choices with `python .laiath/scripts/decide.py record` (any edit touching `gate_files` in `.claude/hooks/_option_pipeline_conduct.json` has blast radius `B3`).
3. **Test-First & Non-Weakening Rule:** Write a failing unit/replay test reproducing the archived failure before modifying implementation code. Never delete, relax, or bypass an existing assertion or size budget (`context_size_guard.py`, `CONDUCT_MAX_CHARS`, `test_runner_manifest.py`) to make a test pass.

---

## 2. Policy `P-ADMIT` — Telemetry Data-Driven Anti-Protection Gate Admission

 Speculative blocking hooks create severe false-positive friction in autonomous runs. A fix plan MUST NOT introduce any new PreToolUse/Stop blocking hook or anti-bypass tripwire unless **all three admission criteria** hold:

1. **Organic Telemetry Evidence (`>= 1` real row):** Cite at least one organic violation record (`<jsonl-or-ledger>:<session>:<line>`) from an actual task run — synthetic probes, red-team stress tests, and static "an agent might bypass X" hypotheses are rejected (`0` organic rows -> record as an accepted gap or instruction clarification only).
2. **Single-Owner Scope:** Name the single authoritative owner file in `.claude/hooks/` or `.laiath/scripts/` without duplicating an existing hook's matcher surface.
3. **Explicit `decide.py` Trade-off Against `"accept the gap"`:** Record a decision comparing the proposed gate against `"accept the gap"` (weighing maintenance + false-deny blast radius vs observed failure frequency). Even when admitted, new protection gates have **lowest implementation priority**, scheduled strictly after all P1–P4 bug, parser, and instruction fixes.

---

## 3. Policy `P-ZERO-FP` — `100%` False-Positive Avoidance & Archive Replay

1. **Explicit Write-Form Matching Only:** Any `Bash` protection gate (see `.claude/hooks/protected-path-gate.py` and `.claude/hooks/gap-file-write-gate.py`) may deny **only explicit filesystem write forms** (`>`, `>>`, `tee`, `sed -i`, `cp`, `mv`, `rm`, `truncate`, `dd of=`, or Python/shell open-for-write) whose target operand resolves to a protected path. It MUST NEVER match protected substrings inside read-only commands (`cat`, `head`, `tail`, `grep`, `git log/diff/show`), quoted arguments, heredocs, commit messages, regexes, or unrelated segments of `;`/`&&`/`||` chains.
2. **`100%` Archive `Bash` Replay (`0` Newly Denied Honest Calls):** Replay every logged `Bash`, `Agent`, `Write`, `Edit`, and `AskUserQuestion` call from the audited telemetry archive against modified hooks and verify **zero (`0`)** honest calls flip from allow to deny/block.
3. **Honest-Command Battery & Root-Cause Narrowing:** Pair every deny test with an honest-command battery naming protected markers in read-only, quoted, and chained positions. If any false positive occurs, narrow the write-form parser — **never** patch around a broad regex by appending one binary name to an allowlist.

---

## 4. Policy `P-ALIGN` — `100%` Design Alignment or Empirical `Design-Defect Proof`

1. **Default `100%` Contract Alignment:** Every hook, script, and prompt fix must align `100%` with the repository's promoted design contracts (`docs/harness/option-pipeline-v2.md`, `CLAUDE.md`, `.claude/hooks/claim_schema.json`, `.claude/hooks/README.md`), with explicit user safety/scope rules outranking convenience shortcuts.
2. **Mandatory `Design-Defect Proof` for Any Contract Departure:** Departing from a written design clause or hook doc comment is prohibited **unless** the fix plan contains a dedicated **`Design-Defect Proof`** block naming:
   - **Clause Cited:** `read:<design-or-hook-file>:<start>-<end>` quoting the exact clause;
   - **Empirical Contradiction:** the organic telemetry failure (`<jsonl-or-ledger>:<line>`) or runtime invariant proving that following the written clause caused context pollution, false blocks, credential exposure, or a broken invariant; and
   - **Paired Synchronization:** simultaneous updates to the governing doc/comment and text-vs-code conformance tests (`test_option_pipeline_conduct_hook.py`, `test_option_pipeline_agents_commands.py`, `gen_claim_text.py --check`, `flow_verify.py`).
3. **`D8` Sibling-Branch Non-Overlap:** Cross-check `D8_sibling_branch_dedup` before finalizing file targets; exclude defects already fixed on unmerged sibling branches and place shared test-manifest additions in non-overlapping sections so `git merge-tree` stays conflict-free.
