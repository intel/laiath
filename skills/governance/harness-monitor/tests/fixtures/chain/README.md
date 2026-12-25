# Session-chain fixtures (sanitized real samples)

Only structural keys are kept (see `sanitize.py`); every text/content/thinking/input
string is dropped or `"x"`; uuids and session ids are verbatim (they are the link keys).
File stems are the real Claude Code session ids.

| set | files (source stem) | which link condition fails / holds |
|---|---|---|
| `positive_ca56/` | 845c820b -> ca56262d (+ `agent-abbcd2bdd2f3ae7fe` under both stems, byte-identical, RT-20) | all three hold |
| `positive_ae8c/` | ae8c47de -> 8e60c1ab (LAIATH_2 project) | all three hold |
| `negative_resume/` | 6cd58f45 (12 lines) + 845c820b head cut | (2): first boundary's parent uuid is not in 6cd58f45 |
| `negative_clear/` | 09b2daea -> 381224c9 | (2): b has no compact_boundary |
| `negative_title_only/` | 66342329 -> 3542c715 (2 lines) | (2),(3): b is a title-only shell |
| `negative_other_cwd/` | the positive_ca56 pair, b's cwd rewritten to `G:\other\proj` | (3) |
| `missing_target/` | 18f6091e (continued-in to 855ce5ba) | (1): b file does not exist |

Conditions: (1) a's `continued-in` names b and b's file exists; (2) b's first compact_boundary
`logicalParentUuid` is found in a; (3) same cwd. The multi-hop chain is synthesized in tmp by the test.

Regenerate (read-only on the sources):

    python sanitize.py C:/Users/<you>/.claude/projects
