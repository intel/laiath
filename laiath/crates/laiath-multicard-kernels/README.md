# laiath-multicard-kernels

Multi-card (2-card TP + EP) kernels, kept out of the single-card kernel library.

- Builds one shared library, `laiath_mc_kernels` (`laiath_mc_kernels.dll` + import lib on Windows,
  `liblaiath_mc_kernels.so` on Linux), copied to `target/<profile>` like `laiath_kernels`.
- Contents: Level Zero P2P plumbing (shared context, per-card comm lists, events, push / wait / drain, reduce add, copy) and
  the forked TP2 / EP kernel variants. Every export is `laiath_mc_*`; forked TUs sit in `namespace laiath_mc`, and the library
  is built with hidden visibility plus explicit `LAIATH_MC_API` exports.
- Dependency direction: this crate -> `laiath-kernels` (Rust `GpuDevice` / `DeviceBuffer`; C exec-ctx API and
  `laiath_get_active_queue_ptr`). `laiath-kernels` and `laiath-engine-base` never depend on it; `laiath-multicard` depends on
  both; `laiath-engine` depends on `laiath-multicard` only under feature `multicard`.
- Build: own `build.rs`, reads `DEP_LAIATH_KERNELS_{ROOT,IMPLIB,INCLUDE}` (from `links = "laiath_kernels"`), host-links against
  `laiath_kernels`. Single-card builds never compile it. Features: `sycl`, `mock-kernels`.
- Load: Windows finds both DLLs by the exe directory rule. Linux: bare `NEEDED liblaiath_kernels.so`, RUNPATH `$ORIGIN`.
- Tests: each kernel `.cpp` has a CPU reference row in this crate's `tests/pytorch_reference_test.rs` (RC28).

Design and the decoupling audit: `docs/features/multicard-tp-ep.md` section 2.7.
