# 03 Audit

## Purpose
Find defects in the parsed telemetry with lenses and lanes, and write every finding with raw event indexes. Output is a finding ledger of claims that stage 04 will root-cause; nothing here is a fix.

## Inputs
- Stage 02 outputs: scanner report, counts table with the baseline recount, optional digest.
- The agent card [auditor](../templates/agents/auditor.md) for dispatched lanes.
- Scratch under `.laiath/tmp/<task>/`.

## Steps
1. **Choose lenses.** Start with D1-D10 of [SKILL.md](../SKILL.md). Add the ND 14 transcript lenses (tool and hook failure, not first-try success, workaround, user correction, stall, carried-over issue, redundancy, misunderstanding, question put to the user, permission friction, test running, resource use, cost and latency, instruction reachability, parser coverage) and the unknown-issue sweep detectors (retry chains, error then success, near-identical text, idle gaps, follow-ups, rare names, dead ends, mismatch). Add the mechanism lenses: user corrections, Stop-gate false positive versus true positive, reply compliance. A pause or stop outcome is judged by [pause-stop-verify-replay](pause-stop-verify-replay.md), not by a lens alone.
2. **Shard into lanes.** For large inputs shard by bytes and agent type (W50: 14 lane clusters over 6 mains and 1,041 subagent logs). One slice is 0.8 to 4 MB of digest. Each lane worker reads the shared charter ([lane-charter](../templates/lane-charter.md)) first, then a prompt naming only its lane plus an `## Orchestrator Clarifications` block pasted from the orchestrator (hand-pasted prompts slipped at least 4 times in W49: diff the pasted text against the source afterwards).
3. **Detectors first, reading second.** Each lane writes detector scripts (counts) before reading, then reads only the rows behind each count and the windows around errors, blocks, corrections and gaps. A lens with no hit is still reported with its detector and a count of 0.
4. **Finding rules.**
   - A finding without event indexes is not a finding. Cite `read:<path>:<start>-<end>` with the quoted raw lines (ND `investigate-session.md`), and a digest row index `i` is the 0-based raw line.
   - Recount every number against raw rows. Worker findings are claims, not facts: check a sample (W50 checked 17 of 245; 7 recomputed, 8 present only, 2 UNVERIFIED, 0 refuted).
   - A lane returns JSON `schema_version` "1.1.0", `background_work` "none", `loaded_references`, `lane`, `events_read`, `not_read`, `detectors`, `findings`, at most 16384 bytes, and a reply of at most 15 lines. What a lane did not read (ranges, counts) is a result.
   - Fields per finding and ledger columns: [finding-ledger-row](../templates/finding-ledger-row.md).
5. **Second "stream-first" pass.** One worker rebuilds fresh findings `F-nn` from the raw stream before opening any earlier report, then a diff table `K-nn` marks each earlier claim CONFIRMED, CORRECTED, DOWNGRADED, UNVERIFIED or NEW (W49: of 27, 7 confirmed, 12 corrected, 3 downgraded, 2 UNVERIFIED, 3 new). Use it whenever a prior report exists.
6. **Behavioral cold-start pass.** Run the checklist below with a read-only cold-start agent (`check` or `red-team`).
7. **Close the audit.** Each finding states its log and index range and either the class-level fix or why it is out of scope this round; open findings go to stage 04.

## Behavioral analyzer checklist
Static grep cannot judge whether an agent *reasoned faithfully* under `CLAUDE.md` and ` _option_pipeline_conduct.json`. Dispatch a standalone cold-start read-only subagent (`check` or `red-team`) to inspect:
1. **Skill & Command Fidelity:** Did `/laiath:<cmd>` or matched skills read the full `SKILL.md` / reference files and execute mandatory steps rather than improvising from the 1-line description or silently activating unrelated skills?
2. **Claim-Audit Semantic Integrity:** Are `claims/<agent>-<slug>.yaml` entries genuine falsifiable design bets with accurate `path:line` citations, did `claim-reviewer` seats verify cited lines with bounded `Read`, and did `claim-audit-dispatcher` honor mechanical verdicts without prose overrides?
3. **Option-Pipeline & Question Conduct:** Were non-trivial choices (`>=2` routes) routed through `decide.py record` / `/laiath:option-pipeline` *before* acting, or rationalized after the fact / reworded into user escalations after an `option-pipeline-auq` deny? Were credentials (such as `sudo` passwords) ever solicited in chat?

## Ids
| Id | Use |
| :-- | :-- |
| `I-n` | problem catalog row: ID, Category, Finding, Evidence Class, Citations |
| `F-nn` | fresh finding of the stream-first pass: ID, Area, Finding, Observed value |
| `K-nn` | correction row: ID, Prior, Verdict, Fresh value, Action, Corrects F-ID; verdicts CONFIRMED, CORRECTED, DOWNGRADED, UNVERIFIED, NEW |
| `WS<n>-NN` | lane finding (workstream n) |
| `G01..G15` | groups of findings, one origin rule each |
| `R1..R6` | origin rules (class-level fix) |
| `GAP-<id>` | gap table row: Gap, Observed, Origin fix, Test |
| `PC<k>-nn` | plan-check defect |
| `d-<slug>` | decision record |
| `CO-n`, `LAND-`, `SLIP-`, `BASE-`, `WORKAROUND-` | ledger row kinds |

Evidence-Class tags: `Measured-Repo`, `Paper-Proven`, `Untested-Synthesis`. Cluster ids renumber on each dispatch-plan run, so cite a finding id, not a cluster id.

## Outputs
- Lane return files, the finding ledger, optional `F-nn` and `K-nn` tables, the behavioral checklist result.
- A not-read list (ranges and counts) per lane.

## Stop rules
- A finding with no raw event index: forbidden.
- A worker count taken as fact without a sample recount: forbidden.
- Opening an earlier report before the stream-first pass has its own `F-nn` table: forbidden for that pass.
- Giving the cold-start agent your hypothesis instead of the raw artifacts: forbidden.
- Describing a hook defect from a transcript without stating the conduct version of that transcript: forbidden (the hook may since have changed).
- Writing a fix in this stage: forbidden.

## Sources
| Path | What was taken |
| :-- | :-- |
| internal reference repository: audit appendices, lane charter, corrections table | 14 lenses, sweep detectors, per-finding record, mechanism lenses, lane charter, finding fields, return schema, K-nn verdicts (paths in `an internal-only file` (internal only)) |
| session digest (research note) | ids, numbers, lessons |
| `skills/governance/telemetry-forensics/SKILL.md` (HEAD) | checklist text moved here |

## Next
[04 Root cause](04-rca.md)
