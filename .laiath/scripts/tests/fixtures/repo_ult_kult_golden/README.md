# repo_ult_kult_golden

Golden pins of the single-box `kult` remote route (G1, `test_repo_ult_stages_local.py::KultGoldenTests`) and the
repo-ult record (G2, `test_repo_ult.py::RecordGoldenTests`). The JSON files are generated from the code at HEAD, never
edited by hand. Regenerate (once, from unmodified product code) with:

    LAIATH_KULT_GOLDEN_REGEN=1 python -m pytest .laiath/scripts/tests/test_repo_ult_stages_local.py .laiath/scripts/tests/test_repo_ult.py -q -k "KultGolden or RecordGolden"

Verify (no env): `python -m pytest .laiath/scripts/tests/test_repo_ult_stages_local.py -q -k KultGolden` and the same for
`test_repo_ult.py -k RecordGolden`.
