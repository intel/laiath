# Telemetry Forensics Playbook Suite (index)

Suite root: `skills/governance/telemetry-forensics/`. Entry router: [SKILL.md](SKILL.md) (`S-608`). This file is the index: stage map, inventory of every existing telemetry instruction (G1), session directory layout, validators and maintenance.

## 1. Purpose and stage map

Fetch, parse, audit, root-cause and fix a LAIATH or Claude Code telemetry source (an archive, an extracted session folder or an in-flight transcript), then prove the fix and close every finding. Agent cards are prompt bodies for existing agent types; the suite adds no agent type and no hook.

| Stage | Playbook | Runs as (agent type) | Output artifact | Template |
| :-- | :-- | :-- | :-- | :-- |
| 01 fetch | [01-fetch](references/01-fetch.md) | `runner`/`executor` | extracted scratch dir, source manifest | [evidence-index](templates/evidence-index.md) |
| 02 parse | [02-parse](references/02-parse.md) | `runner`/`executor` | `forensics-report.json`, digest, recount table | [evidence-index](templates/evidence-index.md) |
| 03 audit | [03-audit](references/03-audit.md) | `research`, cold-start `check` | finding rows, lane returns | [lane-charter](templates/lane-charter.md), [finding-ledger-row](templates/finding-ledger-row.md) |
| 04 root cause | [04-rca](references/04-rca.md) | `debug` | RCA rows (layer, cause, origin rule) | [finding-ledger-row](templates/finding-ledger-row.md) |
| 05 fix | [05-fix](references/05-fix.md) | `plan`, then `implement` / `debug` | policy-gated fix plan | [fix-plan](templates/fix-plan.md) |
| 06 close | [06-close](references/06-close.md) | `check` | open-work ledger at zero open, checkpoint | [checkpoint](templates/checkpoint.md) |
| pause/stop verify | [pause-stop-verify-replay](references/pause-stop-verify-replay.md) | `runner`/`executor` + `check` | per-stop class table (TP/FP/IB/VB) | none |

Agent cards: [fetch-parse](templates/agents/fetch-parse.md), [auditor](templates/agents/auditor.md), [rca](templates/agents/rca.md), [verifier](templates/agents/verifier.md). Appendices: [agreements](references/appendix-agreements.md), [glossary](references/appendix-glossary.md), [failure patterns](references/appendix-failure-patterns.md), [decisions](references/appendix-decisions.md). Policies: [fix-plan-policies](references/fix-plan-policies.md).

## 2. Inventory of existing instructions (G1)

An internal reference repository is read only (`ND`); paths in this inventory are relative to it. The inventory sources are listed in `an internal-only file` (internal only). Stage uses the vocabulary fetch / parse / audit / RCA / fix / close / verify / pause-stop.

| ND path | kind | purpose | stage | overlap |
| :-- | :-- | :-- | :-- | :-- |
| `instructions/playbooks/telemetry-intent-analysis.md` | playbook | scope, remote package and fetch, safe unpack and WAL ingest, read-only query and 5-lens analysis, citation and redaction audit | fetch, parse, audit | `telemetry_suite/*`, appendices `telemetry-intent/*` |
| `instructions/playbooks/transcript-defect-audit-and-closure.md` | playbook | intake rows, parser coverage, lens pass, unknown-issue sweep, root cause and fix, closure | audit, RCA, fix, close | `transcript-architecture-audit`, `remediation-rca` |
| `instructions/playbooks/transcript-architecture-audit.md` | playbook | scope discovery, log collection, lenses, phased fix plan, dual-track implementation | fetch, audit, fix, verify | `transcript-defect-audit-and-closure` |
| `instructions/playbooks/remediation-rca.md` | playbook | Track A (fix state, sweep), layer and cause, Track B (amend rule), report | RCA, fix | topic `dual-track-remediation`, `guards/rca_row_guard.py` |
| `instructions/playbooks/bash-telemetry-permission.md` | playbook | ingest Bash telemetry, three-tier classification, two-layer hook, 6-check gate | parse, audit, fix, verify | appendices `bash-permission/*` |
| `instructions/playbooks/turn-end-check.md` | playbook | pre-send ledger read, row validation, `reply-check` | pause-stop | topic `turn-end-ledger`, Stop gate |
| `instructions/playbooks/verify.md` | playbook | 3-tier verification, alpha/beta/gamma cold-start verifiers | verify | appendix `phase-deconstruction-and-verification` |
| `instructions/playbooks/investigate-session.md` | playbook | question, census and root-cause session; read-cite rule, open-work ledger | audit, verify, close | `verify.md`, `turn-end-check` |
| `instructions/playbooks/scope-audit.md` | playbook | branch and scope audit before commit; self-challenge | audit, close | `remediation-rca` Stage 4 |
| `instructions/topics/dual-track-remediation.md` | topic | one-screen summary of Track A and Track B | RCA, fix | `remediation-rca` |
| `instructions/topics/turn-end-ledger.md` | topic | ledger rows `done`, `waits`, `transferred`, `blocked-on` | pause-stop | `turn-end-check` |
| `instructions/appendices/telemetry-intent/source-schemas-and-fetching.md` | appendix | Claude and Antigravity schemas, artifact scopes, OTLP, CI artifacts and proxy bypass, safe unpack | fetch, parse | `telemetry_suite/fetch.py`, `archive.py` |
| `instructions/appendices/telemetry-intent/sqlite-and-intent-lenses.md` | appendix | 8-table schema, read-only views, 5-dimension verdicts, CLI recipes | parse, audit | `telemetry_suite/views.py` |
| `instructions/appendices/transcript-audit/defect-lenses-and-closure.md` | appendix | 14 lenses, sweep detectors (idle gaps, retry chains), per-finding record, closure row | audit, RCA, close | `transcript-defect-audit-and-closure` |
| `instructions/appendices/transcript-audit/mechanism-discovery-and-audit-lenses.md` | appendix | live architecture grep, runtime schemas, hook trace, three-zone storage, user-correction and Stop-gate FP/TP lenses | fetch, audit | `transcript-architecture-audit` |
| `instructions/appendices/transcript-audit/phase-deconstruction-and-verification.md` | appendix | census metrics, decoupled fix plan, dual-track, cold-start consensus | fix, verify | `verify.md` |
| `instructions/appendices/bash-permission/incremental-workflow-and-self-improvement.md` | appendix | 8-stage workflow, recipes, 6 checks, ratchets (`--replay-db` zero-FP invariant) | parse, verify | `bash-telemetry-permission` |
| `instructions/appendices/bash-permission/policy-and-three-tier-matrix.md` | appendix | 7 policy principles, deny/ask/allow matrix | audit, fix | `bash-telemetry-permission` |
| `instructions/appendices/dc-std-004/shell-and-liveness-rules.md` | appendix | Rules LV1-LV7 liveness, hang threshold, pause and wakeup monitors | pause-stop | `guards/liveness_status.py`, Stop gate |
| `instructions/appendices/root/operating-discipline.md` | appendix | no-pause rules, gate-block answer, test tiers | pause-stop, RCA | `turn-end-check` |
| `instructions/templates/dispatch/audit.md` | template | cold-start auditor dispatch brief | audit | `verify.md` |
| `instructions/templates/instruction/kit-gap-row.md` | template | kit-gap rows, one per ad-hoc script | close | `dc-std-008.defect-rows` |
| `telemetry_suite/{cli,fetch,archive,parsers,records,db,analyze,views,redact}.py` | cli | `fetch api/jenkins/remote`, `package`, `unpack`, `ingest`, `query`, `analyze`; stdlib, WAL SQLite, read-only queries | fetch, parse, audit | `telemetry-intent-*` appendices |
| `core/log_extract.py` | script | classify human prompts across Claude, Antigravity, OpenCode | parse, RCA | `remediation-rca` |
| `guards/liveness_status.py` | script | read-only HANG/STAGNANT report | pause-stop | LV rules |
| `guards/rca_row_guard.py` | script | enforce RCA cause values, evidence cells | RCA | `remediation-rca` |
| `guards/issue_register.py` | script | `check`, `intake --transcript`, `plan`, `report` | close | `storage/issue_register.py` |
| `projects/laiath/scripts/telemetry_census.py` | script | incremental Claude Bash telemetry ingest, command splitting, census | parse, audit | `bash-telemetry-permission` |
| `projects/laiath/scripts/hook_issue_telemetry_db.py` | script | incremental SQLite issue DB; Stop/Pause quadrants, hook errors, hangs | parse, audit, pause-stop | LAIATH TP/FP definitions (only quadrant classifier found) |
| `projects/laiath/playbooks-and-specs/06-telemetry-forensics-playbook.md` | playbook | LAIATH forensics: 5 stages, D1-D8, encrypted-thinking surrogates, 4 policies | fetch, parse, audit, RCA, fix | LAIATH `telemetry-audit` command |
| `projects/laiath/playbooks-and-specs/04-post-audit-remediation-playbook.md` | playbook | inputs, 7 rules, ten phases, 6-point plan review | fix, verify | `remediation-rca` |

LAIATH side (this repository):

| path | purpose | stage | overlap |
| :-- | :-- | :-- | :-- |
| `.claude/commands/laiath/telemetry-audit.md` | `S-607` command: 5 stages, D1-D10 (links the six playbooks) | audit, RCA, fix | this suite (command stays a thin pointer) |
| `skills/governance/telemetry-forensics/SKILL.md` | `S-608` router, D1-D10 table | all | this index |
| `skills/governance/telemetry-forensics/references/fix-plan-policies.md` | `P-IMPL`, `P-ADMIT`, `P-ZERO-FP`, `P-ALIGN` | fix | cited by 05-fix, never copied |
| `skills/governance/telemetry-forensics/scripts/telemetry_forensics.py` | D1-D10 scanner, safe archive extract | parse, audit | no fetch, no SQLite ingest |
| `.laiath/scripts/gate_replay.py` | outcome oracle replay of Stop/pause gates (TP/FP/IB/VB) | pause-stop | `hook_issue_telemetry_db.py` quadrants |
| `docs/harness/gate-replay-rates.md` | rate definitions (user definitions, binding) and gate registry | pause-stop | pause-stop playbook |

Gaps found in the inventory (this suite fills each): no outcome-based pause/stop verification procedure; idle gap with open ledger items only as a sweep detector; no stage naming the fetch of an in-flight local Claude JSONL; no compaction handling; no per-hook TP/FP rate reporting; the LAIATH scanner is not in the internal reference repository (LAIATH-side asset).

## 3. Session directory layout and caps

Both reference sessions (W49 `20261203-session-a-telemetry-au-7881`, W50 `20261207-minicpm5-transcript-9550`) use: `01-discover/` (user prompt, numbered masters, README evidence index, `appendices/`, `data/`), `02-proposals/` (README, orchestration plan, fix plan), `03-implementation/` (README, checkpoint, `records/` with dispatch plans, prompts, returns, ledger, decisions), `04-verification/`, `scratch/`.

Caps seen in those sessions: `01-discover` 5 direct files and 6 appendices (each appendix <= 1,500 words, masters <= 2,500); `02-proposals` 3 files <= 3,000 words; `04-verification` 4 files <= 2,500 words. Databases live under `.next-dc/datasets/<project>/<session>/`; scripts and results <= 1 MB in `01-discover/data/`. These are ND conventions: in LAIATH keep scratch under `.laiath/tmp/` and task artifacts under the task directory.

## 4. Self-check and validators

```bash
python3 -I skills/governance/telemetry-forensics/scripts/suite_check.py            # rules S1-S7
python3 -I skills/governance/telemetry-forensics/scripts/suite_check.py --rule S6  # one rule
python3 .laiath/scripts/context_size_guard.py
python3 .harness/scripts/check_index.py
.venv/bin/python -m pytest .laiath/scripts/tests/test_telemetry_suite_check.py .laiath/scripts/tests/test_telemetry_forensics.py -q
```

Suite rules: S1 `SKILL.md` size and frontmatter; S2 required files exist; S3 links and `path:line` citations resolve; S4 no frontmatter in references, templates or cards; S5 no stray `.md`, `README.md`, `SKILL.md` or `CLAUDE.md` below the root; S6 the pause/stop doc carries the four user definitions byte-identical and no copied rate; S7 each role card names an existing agent type.

## 5. Maintenance

- New stage or appendix text goes under `references/`; add it to the router table in [SKILL.md](SKILL.md) and to `REQUIRED` in `scripts/suite_check.py`.
- Templates go under `templates/`, role cards under `templates/agents/`; both start without `---` frontmatter (a leading `---` makes `context_size_guard.py` read the file as a skill).
- Never copy a rate or count from `docs/harness/gate-replay-rates.md`; name the command and link the file.
- Run the self-check and the repository validators after every edit.
