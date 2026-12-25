---
description: "Run multi-dimensional forensics, source/design cross-checked RCA, policy-gated fix planning, TDD remediation, and cold-start behavioral post-verification on a LAIATH telemetry archive."
---

# `/laiath:telemetry-audit <archive-path>` — Telemetry Forensics & Remediation Workflow (`S-607`)

User input: `$ARGUMENTS` (required: path to a compressed telemetry archive `.7z`/`.tar.zst`/`.tar.gz`/`.tgz`/`.zip` or an already-extracted telemetry directory).

Load and follow `skills/governance/telemetry-forensics/SKILL.md` (`S-608`) and `skills/governance/telemetry-forensics/references/fix-plan-policies.md` end-to-end across all five stages without pausing on intermediate progress updates.

Stages map to the playbooks `skills/governance/telemetry-forensics/references/01-fetch.md` .. `06-close.md`; a pause/stop gate audit follows `skills/governance/telemetry-forensics/references/pause-stop-verify-replay.md` (TP/FP/IB/VB outcome replay).

## Stage 1 — Safe Extraction, 10-Dimension Triage (`D1`–`D10`), & Cold-Start Behavioral Scan (`references/01-fetch.md`, `02-parse.md`, `03-audit.md`)

1. Choose an untracked scratch extraction directory (`<task>/scratch/telemetry-extract/` or `$(mktemp -d -p <task>/scratch)`, removed when the audit ends) — never extract telemetry archives into tracked repository paths.
2. Run the stdlib multi-channel scanner:
   ```bash
   python3 -I skills/governance/telemetry-forensics/scripts/telemetry_forensics.py \
     --archive "$ARGUMENTS" \
     --work-dir "<scratch-extract-dir>" \
     --repo-root "." \
     --json-out "<out-dir>/forensics-report.json" \
     --md-out "<out-dir>/forensics-summary.md"
   ```
3. Inspect all **10 discovery dimensions** (`D1` recorded `HG-*` gaps & `<task>/hook-errors.jsonl` / `.laiath/.hook-errors.jsonl`, `D2` repo hook denies/blocks & `.claim-ledger`/`.option-pipeline` failures, `D3` genuine human turns + `±5` surrounding events + credential/batching hazards, `D4` pipe-masked `is_error: false` CLI/env failures, `D5` platform `automode-blocked` classifier denials separated from repo hooks, `D6` subagent sidechain `SessionStart:compact` pollution & tool-use misfires, `D7` plaintext `thinking` + assistant narration contradictions + `SubagentHandback` schema drift + post-deny `d-*` rewording, `D8` unmerged sibling branches, `D9` background subagent stall detection (user stall queries, idle `subagents/agent-*.jsonl` `>= --stall-min`), and `D10` indirect transcript corrections without a gap row).
4. Dispatch a **standalone cold-start read-only behavioral analyzer subagent** (`check` or `red-team`) over the raw main + subagent JSONLs, `<task>/` artifacts, `.claim-ledger/`, and `.option-pipeline/events.jsonl` to surface semantic instruction/conduct violations that regexes cannot judge (spurious skill activation, skipped skill bodies, claim prose-reconciliation drift, option-pipeline post-deny rewording vs option routing).

## Stage 2 — Live Source & Design Cross-Checked RCA (`references/04-rca.md`)

1. For every unique issue across `D1`–`D7` and the behavioral analyzer report, re-read the live implementation and governing instruction/design files (`CLAUDE.md`, `.claude/hooks/`, `.laiath/scripts/`, `.claude/agents/`, `docs/harness/`) with `Read` (`path:start-end`).
2. Cross-check every unmerged sibling branch listed in `D8` (`git log <base>..<branch>`, `git diff <base>..<branch>` (base from `.laiath/worktree.yaml`)): mark already-fixed issues `excluded (covered on <branch>)` and hunk-partition shared manifests (such as `.claude/hooks/tests/run_tests.py`) for conflict-free merges.
3. Classify each non-duplicate root cause (`Mechanical Guard Gap`, `Instruction Ambiguity`, `Policy Omission`, `Cognitive/Attention Drift`) and pair false blocks with gate-miss counterparts.

## Stage 3 — Policy-Gated Fix Plan & Cold-Start Plan Review (`references/05-fix.md`)

1. Author a structured fix plan satisfying all **4 Mandatory Fix-Plan Policies** in `skills/governance/telemetry-forensics/references/fix-plan-policies.md`:
   - **`P-IMPL`:** Priority order (hazards/blocks -> real `FAIL` -> silent `NO-EVIDENCE` blind spots -> conduct ambiguities -> tests/docs); `decide.py record` on design choices (`gate_files` = `B3`); test-first TDD.
   - **`P-ADMIT`:** Zero speculative blocking hooks — any new enforcement gate requires `>= 1` organic telemetry violation row (`<store>:<session>:<line>`), in-scope ownership, and a `decide.py` record weighing `"accept the gap"`, scheduled strictly last.
   - **`P-ZERO-FP`:** `100%` false-positive avoidance — explicit write-form matching only, `100%` archived `Bash` call replay (`0` newly denied honest commands), and an honest-command battery.
   - **`P-ALIGN`:** `100%` alignment with promoted design contracts (`docs/harness/`, `CLAUDE.md`) OR an explicit `Design-Defect Proof` citing `read:<doc>:<lines>`, the organic failure row, and paired doc + test updates.
2. Dispatch a **standalone cold-start plan reviewer** (`check` / `red-team`) to verify `100%` finding coverage, cited line ranges, policy compliance (`P-IMPL`/`P-ADMIT`/`P-ZERO-FP`/`P-ALIGN`), and `D8` non-overlap before editing production files. Resolve all blocker/major findings first.

## Stage 4 — Test-First Implementation, Replay Proof, & Repo Validators (`references/05-fix.md`)

1. Write failing unit/regression tests first, then implement minimal fixes across hooks, scripts, agent cards, commands, and docs.
2. Replay archived failing AND honest payloads against updated hooks/parsers, then run:
   - `python3 .claude/hooks/tests/run_tests.py` and `.venv/bin/python -m pytest .laiath/scripts/tests -q`
   - `python3 .laiath/scripts/context_size_guard.py`, `python3 .laiath/scripts/gen_claim_text.py --check`, `python3 .laiath/scripts/hook_launcher_rewrite.py --check`
   - `python3 skills/governance/harness-monitor/scripts/flow_verify.py` (using `--write-hashes` only when hashed prompt/workflow files intentionally changed), `python3 .harness/scripts/check_index.py`, and `python3 .harness/scripts/check_ingestion.py`.

## Stage 5 — Cold-Start Code & Behavioral Post-Verification (`references/06-close.md`)

Dispatch a **standalone cold-start code & behavioral reviewer** (`check`) auditing `git diff`, test/replay outputs, and instruction coherence against the approved plan and raw telemetry findings; resolve every finding to `0` open defects before reporting completion.
