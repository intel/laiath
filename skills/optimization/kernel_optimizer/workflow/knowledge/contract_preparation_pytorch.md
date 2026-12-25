# Contract preparation — pytorch pipeline

How an upstream caller fills the Input Contract when
`pipeline.type == "pytorch"` (the PyTorch pipeline — measurement harness is
currently flashinfer-bench; vllm/sglang/transformers harnesses are future
work on the same slot). Loaded via
`workflow/user_discipline.md`'s contract-preparation rule (Rule 6).

## Field-by-field source

| Field | Auto-derivable? | Source |
|---|---|---|
| `kernel.name` / `combination` | Yes | the flashinfer op/kernel to optimize (e.g. `sdp_decode_paged_2phase`) |
| `kernel.axes` | Yes | from the Definition JSON (`dataset/definitions/<op_type>/...`) or the model config |
| `platform` / `precision` | Yes | target model/op config |
| `baseline.kind` | Usually `"reference_impl"` | a Python `run()` reference (the pilot pattern), OR `"existing_kernel"` for a previously integrated solution — `source_path`/`callable` name the module |
| `tolerance` | **Yes — declare `{metric: "default", value: 0.05}`** | the schema REQUIRES the field (omitting it is a director refusal). `default` maps to the repo's standard lenient gate (elementwise abs-OR-rel 0.05/0.05, 3% quota, no outlier cap since 2026-09-09 -- user_discipline Rules 6 and 9; `value` is ignored for `default`). A user-chosen named metric (`max_rel_err`/`max_abs_err`/`cosine_sim`) wins verbatim as a STRICT single comparator -- only with an explicit product reason |
| `io_buffers` shapes/dtypes | Yes | from the Definition's `inputs`/`outputs` (shape axes + dtype) |
| `io_buffers` bin FILES | **No — must be produced** | see below |
| `pipeline.integration_point` | Yes | `flashinfer_bench.apply:<kernel.name>` (the dispatch table key) |
| `pipeline.paths.harness_repo` (currently the flashinfer-bench repo) + `kernel_package` | **No — must be provided** | absolute paths on disk; Rule 4 forbids guessing |
| `pipeline.paths.python_env` | **No — must be provided** | the caller's conda env (`bin/python`); the caller guarantees torch/oneAPI alignment (reference: torch 2.10.0+xpu <-> intel-sycl-rt 2025.3.1 <-> oneAPI 2025.3) |
| `budget.attempts` | Optional | default 10; macro costs 2x |
| E2E validation (integration) | Yes | `apply()` dispatch sanity on the pilot inputs — no named case needed (contrast LAIATH) |

## Bin file production

Same discipline as the LAIATH side, but the reference is the PyTorch
reference instead of an existing kernel:

1. Shapes/dtypes from the Definition JSON.
2. Input data: random (functional-only) or exported from a real serving run
   (the honest workload). The pilot pattern is
   `workflow/pilot_cases/<case>/gen_pilot_data.py` (random + `output.bin`
   from the reference `run()`).
3. Reference output: run the reference implementation
   (`meta.baseline.callable`) once on the inputs and capture
   `output_bins[0]` — `reproduce_baseline.py` in the pilot dirs is the
   pattern.
4. `"format": "bin"`, raw little-endian, exact byte counts.

## For full-fidelity real workloads (not random)

If the user wants the optimization driven by real serving data, collect it
via the flashinfer-trace dataset conventions (`Definition` + `Workload` +
traces — see the `onboard-model` skill in the flashinfer-bench repo): the
workflow accepts any `io_buffers` whose shapes/dtypes match the Definition;
the bins can come from a real captured workload.
