# Contract preparation — LAIATH pipeline

How an upstream caller (a LAIATH-side session, or any agent wrapping
`kernel_optimizer.workflow.js` with `pipeline.type == "LAIATH"`) fills the
Input Contract fields. Loaded via `workflow/user_discipline.md`'s
contract-preparation rule (Rule 6); read this file when the declared
pipeline is LAIATH.

The schema (`workflow/contracts/input_contract.schema.json`) marks these
REQUIRED: `contract_version`, `kernel`, `platform`, `precision`, `baseline`,
`tolerance`, `io_buffers`, `pipeline`. Missing/malformed -> `director_agent`
refuses, and that refusal is correct: fill everything below before calling.

## Field-by-field source (what the upstream can derive vs must ask)

| Field | Auto-derivable from LAIATH? | Source |
|---|---|---|
| `kernel.name` / `combination` | Yes | the kernel(s) to optimize — `crates/laiath-kernels/sycl/*.cpp` exported symbol (e.g. `sdp_decode_multiq_v2_lgrf`), or the model layer that calls it |
| `kernel.axes` | Yes | from the kernel source's template/shape constants, or the engine call site (`laiath-engine-base/.../forward/`) |
| `platform` / `precision` | Yes | the target model's config (device, dtype, accum_dtype) |
| `baseline.kind` | Yes | `"existing_kernel"` for LAIATH — the baseline is the already-built kernel in `laiath_kernels.dll` (Windows) / `liblaiath_kernels.so` (Linux); `source_path`/`callable` name the exported symbol |
| `tolerance` | **Yes — declare `{metric: "default", value: 0.05}`** | the schema REQUIRES the field. `default` maps to the repo's standard lenient gate (abs-OR-rel 0.05 / 0.05, 3% quota, no outlier cap -- user_discipline Rule 9); a user-chosen named metric wins verbatim as a STRICT single comparator |
| `io_buffers` shapes/dtypes | Yes | from the kernel's FFI signature / engine buffers |
| `io_buffers` bin FILES | **No — must be produced** | see "bin file production" below |
| `pipeline.integration_point` | Yes | the LAIATH call site symbol, e.g. `laiath::kernels::qkv_gemm` |
| `pipeline.paths.laiath_root` | **No — must be provided** | absolute path of the LAIATH Cargo workspace directory, the folder that holds `Cargo.toml`, `crates/` and `target/` (in the LAIATH repo this is `<repo>/laiath`, not the repo root), for the exact LAIATH copy on disk (this box has many copies; discipline Rule 4 forbids guessing) |
| `budget.attempts` | Optional | default 10; an explicit optimization request should state it (remember: macro direction costs 2x) |
| E2E case (for integration) | Partly | see "E2E case" below |

## Bin file production (the mandatory prep step)

`io_buffers.input_bins`/`output_bins` are real files the golden ULT and the
Rust kernel ULT read. The upstream must produce them BEFORE calling the
workflow — nothing inside the workflow generates them:

1. **Shapes/dtypes**: from the kernel FFI / engine buffer allocation.
2. **Input data**: either (a) real values exported from the engine at the
   call site (the honest workload), or (b) random data with the same
   shape/dtype (functional-correctness-only — the pilot cases do this, see
   `workflow/pilot_cases/*/gen_pilot_data.py` for the pattern).
3. **Reference output**: run the EXISTING kernel once (via
   `laiath_kernels.dll` / `liblaiath_kernels.so` exports or a LAIATH kernel test) on those inputs and
   capture its output as `output_bins[0]`. With ctypes: `laiath_gpu_init(dev)`, `laiath_gpu_malloc_device`,
   `laiath_gpu_memcpy_h2d`, the kernel export, `laiath_gpu_sync`, `laiath_gpu_memcpy_d2h`,
   `laiath_gpu_free`, `laiath_gpu_shutdown` (`ffi.h`). On Linux source the oneAPI environment
   first (the .so needs `libsycl.so`). Keep the script and its output under the checkout
   temp root, never in a system temp dir. The golden ULT gates every
   candidate against this file — garbage in, garbage gates.
4. **Format**: `"format": "bin"`, raw little-endian, exact shape*dtype byte
   counts (the golden ULT validates sizes at load).

## E2E case (integration_agent's verification vehicle)

`integration_agent` resolves a case from the LAIATH repo's case registry
(`run-case-local`-style named WL cases) that exercises
`pipeline.integration_point`; if none exists it builds the smallest E2E
configuration that calls it once. The contract has no `case_name` field —
if the user has a specific case in mind, state it in `meta.task` (or
`meta.hints`) so the agent picks it deterministically instead of searching.

If the model's decode runs a whole-step megakernel by default (for example the
llama path while `LAIATH_LLAMA_MEGA` is not `0`), the per-op call sites are skipped
and neither the baseline nor the candidate runs in decode. Say so in `meta.hints`;
the E2E case must turn the megakernel off to exercise the candidate.

## `task` / `hints` recommendations

- `meta.task` should name: the kernel, the target pipeline behavior, and any
  explicit case/workload the user wants the integrated candidate validated
  on.
- `meta.hints` should carry the optimization-relevant domain knowledge (the
  pilot cases demonstrate: roofline analysis, known stall sources, GQA
  sharing, DPAS-vs-scalar regime hints).
