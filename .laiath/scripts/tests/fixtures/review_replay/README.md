# Review replay fixture (review_score v2)

Source: copied on 2026-12-03 from `.laiath/tasks/12-03-pr-review-pass-fail-only/scratch/replay-fixture/`, itself a
read-only copy of the original review task `11-30-review-...-minicpm5-2b` (head `ea9e393ae849`, which ended
`INCOMPLETE-HUMAN`). Used by `../../test_review_score_replay.py`. Nothing here is re-run; it is data only.

Trimmed (the scorer reads only what is kept):
- `pr-scope.json`: claims keep `id kind models paths features`; `required_paths`. Quotes and evidence dropped.
- `reach.json`: items keep `key claimed source kept unrun_reason evidence`; notes dropped.
- `impact.json`: `head_sha merge_base base_keys registry_changes` and items with `key kind sources evidence part`.
- `check-findings.md`: only the two `## pr-review ea9e393ae849...` sections, only the `FINDING`, `REACH-ADD` and
  `RTR-CONFIRMED` lines, each cut at 400 characters.
- `report-redteam.md`: only the `CHALLENGE` lines, each cut at 400 characters.
- `review-score.v1.json`: the v1 result (status INCOMPLETE) reduced to `head_sha merge_base status verdict incomplete
  human_only claim_cases ult` and per key `key status unrun_reason cases`; it is the source of the per-case head/base
  states and of the repo-ult state (`not_green`, both stages unrun) that the test turns into synthetic run records.
- `pr-intake.json`: trimmed from the review intake to `head_sha merge_base number files kernel_touched harness_touched`; the replay feeds `files` and `kernel_touched` to `rs.ult_relevance`.
