# ISA gate scripts for kernels that wait on memory

Copied from the release gates of the second decode megakernel family (Apache-2.0); Chinese
docstrings and error messages translated to English, nothing else changed. Method and what each
check proves: [`../../references/isa-gates-for-sync-kernels.md`](../../references/isa-gates-for-sync-kernels.md).

| script | checks |
|---|---|
| `check_wait_load_isa.py` | every intended L1-uncached wait load traced LLVM IR (cache code 2) → vISA id → final LSC send; prefetches (null destination) counted separately |
| `check_atomic32_wait_sites.py` | atomic width (`d32` / `a64`) and address space at each wait site, IR → vISA → send (imports the two scripts below) |
| `final_isa_artifact.py` | binds a dumped ISA attempt to the code actually selected in the zebin (IGC can dump a spilling attempt and a retry with the same name and GRF count) |
| `collect_inflight_resources.py` | GRF, spill size and spilled declarations per kernel (`private_size` is not spill) |

Input: an IGC dump directory of the **complete** JIT kernel (`IGC_ShaderDumpEnable=1`,
`IGC_DumpToCustomDir=<dir>`; `*_codegen.ll`, `*.visa.ll`, `*.visaasm`, `*.asm`, the zebin) and a
kernel-name regex. Run each script with `--help` for its arguments; Python 3.9+, no other
dependencies. They are written for the kernels they came from (kernel-name patterns, the
atomic32 / payload64 split); adapt the patterns, keep the checks.
