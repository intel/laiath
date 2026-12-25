# Evidence index template

Copy into `<task>/scratch/evidence-index.md` and fill every block. A number with no recompute method is written `UNVERIFIED:`.

## Fetch manifest
| field | value |
| :-- | :-- |
| ref audited and sha | `<ref>` `<sha>` |
| conduct version of the transcripts | `<v>` |
| host / user | `<host>` / `<user>` |
| source (URL, path or archive) | `<src>` |
| archive sha256 | `<sha256>` |
| bytes | `<n>` |
| fetched at (UTC) | `<time>` |
| command (token env name only) | `<cmd>` |
| inputs present | transcripts `<y/n>`, events.ndjson `<y/n>`, token logs `<y/n>`, compaction rows `<y/n>` |

## Timeline
| T | When | Step | Result |
| :-- | :-- | :-- | :-- |
| T0 | `<time>` | intake and census | `<result>` |
| T1 | | | |

## Clue trajectory
One line per clue in the order found: clue, where seen (`<path>:<index>`), what it ruled in or out.

## Inventory
| # | File | Kind | Central Topic |
| :-- | :-- | :-- | :-- |
| 1 | `<path>` | `<main log / subagent log / scanner report / digest / dataset>` | `<topic>` |

## Counts
| number | value | method (script path) | raw source | state (`recomputed` / `UNVERIFIED:`) |
| :-- | :-- | :-- | :-- | :-- |
| prompts | | | | |
| turns | | | | |
| tool errors | | | | |
