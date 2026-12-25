# Finding and ledger row templates

## Lane finding (one per finding, fields in this order)
| field | content |
| :-- | :-- |
| id | `WS<n>-NN` |
| cat | lane category (for example E1-E8, S1-S3) |
| pointer | `read:<raw log name>:<first i>-<last i>` (`i` = 0-based raw line index) and the quoted raw lines |
| count | number of events, with the detector name; `UNVERIFIED:` if not recomputed |
| lens | lens name (D1-D10 or an ND lens) |
| layer | gate, message, instruction, parser, tool, workflow |
| cause class | policy omission, ambiguity, drift, mechanical guard gap, tool defect, data gap |
| origin rule | the rule or gate behind it (`R<n>`) |
| siblings | siblings checked and how |
| fix | class-level fix |
| test idea | test or lint that would catch a regression |
| state | `open` |

## Problem catalog row (`I-n`)
`ID | Category | Finding | Evidence Class | Citations`

## Fresh finding row (`F-nn`, stream-first pass)
`ID | Area | Finding | Observed value`

## Correction row (`K-nn`)
`ID | Prior | Verdict | Fresh value | Action | Corrects F-ID`
Verdict is one of `CONFIRMED`, `CORRECTED`, `DOWNGRADED`, `UNVERIFIED`, `NEW`.

## Open-work ledger row
`ID | Item | Resolution / Pointer | State`
State is one of `open`, `done`, `transferred:<session>`, `blocked-on:<row>`. A deferral is `done` with the reason, blocker and follow-up written in the Resolution cell. A close needs zero `open` rows.
