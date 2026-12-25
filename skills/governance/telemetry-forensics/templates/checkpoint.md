# Checkpoint <n>: state of the session at <commit>

Rebuild the state from here after a compaction. Open work and its states are in the ledger below (the source of truth). Stage: [06-close](../references/06-close.md).

## Done

- <deliverable, commit, evidence pointer>

## Open

- <row id, item, blocker or next owner>

## Unverified

- <claim, why unchecked, who checks it>

## Ledger

| ID | Item | Resolution / Pointer | State |
| :-- | :-- | :-- | :-- |
| 1 | <item> | <file:line or commit> | open |

States: `done`; `done reason:DEFERRED blocker:<x> follow-up:<registry>#<session>:<F-id>`; `transferred:<session>`; `blocked-on:<row>`; `open`. The session ends with zero `open` rows.
