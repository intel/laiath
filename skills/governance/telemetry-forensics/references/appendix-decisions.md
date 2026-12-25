# Appendix: decision log

Decisions that shaped this suite and its inputs. Each decision is kept in the repo's decision ledger (`python3 .laiath/scripts/decide.py list` lists them, `decide.py show <id>` prints one; the command takes one positional id). A standing user decision that has no ledger record is cited by topic in [appendix-agreements.md](appendix-agreements.md).

## 1. Playbook-suite decisions

| topic | decision | alternatives rejected | revisit trigger |
|---|---|---|---|
| suite layout (T1) | `skill-suite-dir`: the suite lives in `skills/governance/telemetry-forensics/` | `docs-plus-thin-skill` (router plus docs under `docs/harness`) | "check_index requires a row per references file and the suite is too large" |
| agent cards (T1) | `cards-in-suite-dir`: agent cards are prompt templates, no new agent type | `reuse-existing`: no cards | "a role needs its own write gate or tool list" |
| index rows (T0) | `none`: no per-file INDEX row | `per-file`: a row per reference file | "check_index.py starts walking skills/*/references" |
| plan mode (T0) | `fullplan`: the plan agent on a general task | `retype`: set type feature-enable with scope and red-team | "a hook denies plan or implement on a general-type task" |

## 2. Outcome-oracle decisions (open revisit triggers)

All six records carry `check_status: not-run`. The ledger holds them even though an earlier scope note says they were not recorded as made; the ledger wins. Treat the triggers as open.

| topic | chosen | alternative rejected | revisit trigger |
|---|---|---|---|
| reworded or corrected counts (T1) | `tp-flagged`: TP with a corrected or reworded count | `unknown-reworded`: class unknown | "hand labels show reworded-TP rows are mostly not real corrections" |
| unknown-class rates (T1) | `both-rates`: primary plus lower-bound column | `exclude-unknown` | "unknown share exceeds half of stops on a gate" |
| nudge handling (T1) | `all-nudge-or-open-ready` | `all-any-nudge` | "more than half of session A nudges land in unknown" |
| human messages after open-ready stops (T1) | `regex-plus-open-ready` | `regex-cap80` | "non-regex human messages after open-ready stops are mostly new instructions" |
| own-list stops (T1) | `own-list-heuristic` | `own-list-unknown` | "hand labels flip most own-list IB rows to VB" |
| default liveness matching (T0) | `keep-impl` | `stricter` | "hand labels show unmatched-live VB rows are mostly IB" |

## 3. Standing user decisions without a ledger record

| topic | decision | status |
|---|---|---|
| question scope | All decisions inside the user's allowed question scope are pre-approved except the claim-audit changes | verified-raw, quote in [appendix-agreements.md](appendix-agreements.md) |
| valid-stop criterion | The four valid-stop bullets are an audit criterion for the stop-hook source | verified-raw |
| hook text | Hook text is an exact copy of a visible instruction, rules are tiered | verified-raw |
| outcome classes | TP/FP/IB/VB are outcome-based | verified-raw |
| claim audit | Claim audit mode is off by the user | unverified-summary (queued row, origin not read) |
