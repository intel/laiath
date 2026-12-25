# j60_keys: captured CI output replay fixture

A captured CI output sample (a validation testset, its run records and the driver scenarios), used to
replay the freshness-key computation of the validation tooling.

## Sources (sha256)
- `validation-testset.yaml`: byte copy of the captured testset
  b47ff1646d55434f16b42c49eed77f82e602f361a172cd4fcf0cee86cdac57f3 (so `def_hash` matches the records)
- `validation-runs.jsonl`: from the captured run records
  5679ec1f0609271ce489e816cf551a16d573f7d556555bcd6b0050e721799029
- `scenarios/`: every file of the captured task's `scenarios/` directory except `__pycache__`
  - ensure_build.sh a799ec71ab741326f861ff457d2f00517873c7c683b9b01f8a67459ecbc0f0f7
  - host_tier_live.py 6d12557fa6357de777268bcfe29c6742dc4b54354828c489ea147925621b8ab4
  - perf_compare.py bf39fab2e607e0f2097b0d24cc657a2db6e469a04423ae385c8db93fa577cdab
  - restore_tier_bench.py ff40b240a4066ef47d32f3aea1feb24f7a0b97ad3c4cb2864ab4e9a2e50b7c46
  - run_live.sh 19dc7d9e4326ac5053b27ca94dbacb73886f6065657c589d335f64f7de1f1f32
  - run_perf_case.sh 4afb79fe0a95babec5aab39577d26e2adc1af1c44c80b3c5f2759443e49860c2
  - s7_verdict.py 60205e484dc2838b8d716cea11037c19f2fa8b046fa1d7d2b3c34091cb67e1d1

## Stripped
The runs file keeps the 60 non-`at_base` records (4 `at_base` lines of 64 dropped), in order,
with `case_def` and `evidence` removed. `def_hash`, `drivers`, `tree`, `promoted_at`,
`outcome`, `timestamp`, `sources` and the rest are kept.

## Scenarios are older than the record keys
The `drivers`/`tree` keys in the records were computed from the scenario files as they were
at run time. The `scenarios/` copy is an OLDER edit of those files (the copy was taken
before later driver edits), so recomputing keys from it will not reproduce the recorded
`drivers` hash; the replay test must account for that (see `_test_validation_replay_j60.py`).
The whole directory is kept because the replay test shares `s7_verdict.py` between several cases and names seven driver files.

## Size
About 167 KB of content (over the 150 KB target: the whole scenarios dir is required by the replay test, about 85 KB); no file matches the root `.gitignore` (no `*.log`).
