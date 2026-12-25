# workloads/ (LAIATH part)

This folder holds only the files LAIATH's own harness, tests and build read.

| file group | LAIATH reader |
|---|---|
| perf-sweep chain: `perf-sweep/prompts.json`, `tests_e2e/test_perf_sweep.py`, `tests_e2e/conftest.py`, `tests_e2e/pytest.ini`, `tests_e2e/server_echo.py` (`quality_capture.py` is imported only by `test_perf_sweep.py`; `test_quality_capture.py` is its unit test) | `.laiath/scripts/perf_vs_base.py`, `regress_parity.py`, `pr_review.py` |
| `ci-profiles/*.json`, `ci-profiles/resolve_ci_profile.py` | `.laiath/scripts/validation_status.py`, `perf_vs_base.py`, `pr_review.py` (profile by `server.profile` name) |
| `ci-profiles/wl_capacity_model.py`, `ci-profiles/SERVER_CLI_FLAGS.md` | `.claude/commands/laiath/memory-formula.md`, `wl-catalog-add.md` and their `.harness` manifests (docs, not scripts) |
| `tests_e2e/openai_client.py`, `tests_e2e/anthropic_client.py` | `skills/release-notes/scripts/runner.py` |
| `tests_catalog.csv` | `.laiath/scripts/pr_todo.py`, `validation_status.py` case pool, `/laiath:run-case-local`, `/laiath:run-ci-local` |
| `test_markers.yaml` | `laiath/crates/laiath-test-macros/build.rs` |
| `decisions/` (prompt parity fixture and its generator) | `laiath-api` `decisions_prompt_parity.rs` |
| vision oracles: `scripts/*.py`, `scripts/*.f32.bin`, `prompts/mathv-1327.jpg` | vision / ViT Rust tests |
| `def/wl-*.md` | `skills/release-notes` `case_gen.py` |
| `prompts/wl-08-parallel-sessions-32k.json` | `wl08_mtp_bench.rs`, `case_gen.py` |
| `tests_e2e/test_metamorphic_bundle.py` | `_test_metamorphic_bundle_driver.py` |
| `prompts/prefill-determinism-8k.json` | `prefill_determinism_8k_test.rs` |

## Quality-test catalog: `tests_catalog.csv`

Lists the quality-test cases LAIATH's harness can run locally: the perf-sweep cases, the chat-template e2e
cases and one `rust/<crate>` unit aggregate per crate. One row per case, 20 columns (header is the source of
truth): `id`, `tier`, `file`, `class`, `test_name`, `count`, `description`, `type`, `exe`, `needs_live_server`,
`api`, `needs_gpu`, `runner`, `xml`, `suite`, `judgment`, `input`, `feature`, `model`, `quant`. `quant` names a
`ci-profiles/<name>.json` profile; `runner` is `built-in` for every row here; `id` values are stable keys.
To add a row, follow `.claude/commands/laiath/wl-catalog-add.md`.

## Provenance: `prompts/prefill-determinism-8k.json`

Extracted from `workloads/prompts/wl-05-document-summary.json` (since removed; the workload is described in `workloads/def/wl-05-document-summary.md`) at LAIATH HEAD
`cac5dd261`, selector `requests[id=summary-quality]` (that one request kept
unchanged; every other top-level key copied unchanged).
