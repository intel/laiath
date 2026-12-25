# Model baselines

`<model>.json` is the frozen result of one fully passing model-enable run: the sha256 of the greedy content of every
2a (prompt, thinking) cell, the numeric 2b-1 and 2b-2 metrics (2b-2 absent when the run had no BF16 reference), the
commit, the GGUF sha256, the server arguments and the date.

- Promoted by an explicit runner step, only after the first full PASS of 2a, 2b-1, 2b-2 and 2c at one commit:
  `python workloads/modelenable/me_baseline.py promote --model <model> --from <out dir> --commit <sha>`.
  It refuses when any report is missing, not PASS (NOT_RUN never qualifies) or from another commit.
- Used by row5, `me_baseline.py check --model <model> --from <out dir>`, for a performance change on a model that is
  already enabled: the 2a content hashes must be equal and no 2b metric may be worse than its baseline by more than 5%.
  Without a baseline it prints `ME_ROW5 NOT_RUN`. Row5 is not acceptance of a new-model enable.
