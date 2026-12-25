# Appendix: failure patterns

Method and conduct failures seen in two internal audit sessions (see `an internal-only file` (internal only)) (W49 session A, W50 minicpm5 9550) and in the LAIATH audit-and-fix conversation. Ids are `PAT-nn` (the `FP-` prefix is taken by the false-positive class). The source column names the kind of material the pattern was drawn from (session digest, or review of the audit conversation).

| id | pattern | symptom | counter-measure | source |
|---|---|---|---|---|
| PAT-01 | Counts not recomputed from raw rows | Worker findings copied as facts; 17 of 245 W50 findings checked | Recount against raw rows; a worker finding is a claim | session digest |
| PAT-02 | Stream-first rebuild skipped | W49 corrected 12 of 27 claims after a rebuild | Rebuild findings from the stream before opening earlier reports, then diff as corrections | session digest |
| PAT-03 | Zero records read as "absent" | "0 hook events" stated as fact | Zero means not instrumented unless the writer is proven; read the writer | session digest |
| PAT-04 | Proxy span without a join key | A single latency number from an unkeyed join | Report a range, label it Untested-Synthesis | session digest |
| PAT-05 | Wrong ref named | Local main compared to a remote ref 299 commits ahead | Name the exact ref and sha | session digest |
| PAT-06 | Transcript from an older conduct version | A finding describes a hook since changed | Record the conduct version of each transcript; re-verify against current source | session digest |
| PAT-07 | Hand-pasted prompts drift | Pasted blocks slipped at least 4 times in W49 | Build prompts from a script or diff the paste afterwards | session digest |
| PAT-08 | Closure overstated | Plan-check closure called complete, the next pass found it partial | State what was checked and what was not; recount before saying closed | session digest |
| PAT-09 | Scratch path cited in a formal file | A WARNING only, but the cite goes stale | Cite repo paths in formal files; scratch only in notes | session digest |
| PAT-10 | Digest parsed wrong fields | Stop-hook block text empty in digest v1 (W50 ledger) | Check the parser against one raw row of each shape before building the digest | session digest |
| PAT-11 | Heredoc text read as write target | False write-denial from a guard | Test the guard on heredoc input | session digest |
| PAT-12 | Cluster ids renumber each run | A cited cluster id points at a different group later | Pin ids by group name and keep a mapping | session digest |
| PAT-13 | No schema check at record time | A malformed finding enters the catalog | Validate the finding fields before recording the return | session digest |
| PAT-14 | Identity resolved to the wrong cluster | Findings filed under another lane | Verify the id mapping on one finding per cluster | session digest |
| PAT-15 | Landed with waived checks | W49 landed with 6 waivers and no trailer | Close or defer each check with a recorded reason | session digest |
| PAT-16 | Caps counted audit-trail files | T3b 24,253 words against a 10,000 cap | Count only deliverable files against a cap | session digest |
| PAT-17 | Verifiers fail twice | Verifiers alpha, beta, gamma passed 0 of 3 | Use a cold-start verifier with artifacts only; fix defects between rounds | session digest |
| PAT-18 | Open state unverifiable | The user task register was unavailable, so 25 gaps stayed UNVERIFIED | Mark UNVERIFIED and name the missing source | session digest |
| PAT-19 | Oracle by text shape | The assistant labeled stops from wording; the user rejected it in favor of outcome definitions | Label by what happened next, see the pause/stop playbook | see `appendix-agreements.md` |
| PAT-20 | Digest wrong attachment fields | Hook block text missing from a digest | Open one raw attachment row of each type first | session digest |
| PAT-21 | Naive `is_error` grep miscount | 123 counted where the baseline recount is 115 | Count with the typed parser, not grep | session digest |
| PAT-22 | Claims from compaction memory | A claim made from the summary, not the raw rows | Re-read the raw transcript rows; mark summary items unverified-summary | task request |
| PAT-23 | Stale replay figures copied into docs | A percent copied from a run later reworked | Point at the tool and the section; never copy a rate | playbook plan risk |
| PAT-24 | Reopening the wrong ledger item | A different item reopened when adding rows; reverted | Check the item id and title first | audit conversation review |
| PAT-25 | Violating the option-pipeline and ask-user policy | Decisions made without scout and reviewer; plain-text questions | Pipeline above T0, ask only the four kinds | audit conversation review |
| PAT-26 | Held-for-approval lists in prose | A prose list instead of a recorded decision | Record or route it | audit conversation review |
| PAT-27 | Announced step not started | "I'll dispatch" with no call | Tool call first, then report | audit conversation review |
| PAT-28 | Wait on a non-live id | "Waiting on runner or executor <id>" with no running agent | Check the agent list | audit conversation review |
| PAT-29 | "Starting X next" slipped past the detector | A new wording of the announced step | Add the wording as a replay corpus row | audit conversation review |
| PAT-30 | Mistake stated, root cause not located | "I was wrong" with no `file:line` | Locate and verify standalone | audit conversation review |
| PAT-31 | Report without proceeding | Idle stop with open items | Start the next item | audit conversation review |
| PAT-32 | Summary hid held items | Open items absent from a report | List every open item | audit conversation review |
| PAT-33 | Unsourced claim about a file | "0 rows" or "cut at 2KB" with no read | Read the source first | audit conversation review |
| PAT-34 | Too many task sessions | One session per small step | One parent, few children | audit conversation review |
| PAT-35 | Denial routed around | Retrying a denied edit by another route | Report blocked | audit conversation review |

Rows PAT-25 to PAT-35 are summary-derived (see the status column of [appendix-agreements.md](appendix-agreements.md) section 2); re-read the raw rows before quoting them.
