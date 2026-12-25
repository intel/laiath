# laiath-kernels

GPU compute kernels for the LAIATH engine. This crate compiles the SYCL/ESIMD
kernels (via Intel's `icpx` DPC++ compiler) into native DLLs and exposes them to
the Rust workspace through a thin FFI surface. **All kernel compilation is driven
by `build.rs`** — there is no separate CMake/Ninja step in the CI path.

> Ownership note: all SYCL kernel *design/implementation* (`sycl/`) is routed
> through the `kernel-design-impl` agent (see repo `AGENTS.md`). This README
> documents the **build orchestration** (`build.rs`) and its optimizations.

---

## What gets built

`build.rs` produces **two DLLs** (and nothing else — do not add more):

| DLL | Contents | Why separate |
|-----|----------|--------------|
| `laiath_kernels.dll` | The main kernel set (~40 `.cpp` TUs: dequant, attention, GDN, ESIMD, MoE, TurboQuant, OSCAR, oneDNN ops, …) | Default register mode |
| `laiath_kernels_lgrf.dll` | The doubleGRF (256-GRF) satellite kernels (Q4_0 chunked GGEMM, LGRF SDP, DPAS GGEMV, OSCAR fused decode, …) | `icpx` applies `-doubleGRF` **globally** per invocation, so the 256-GRF kernels must live in their own DLL |

Both DLLs + the co-located `dnnl.dll` land in `target/<profile>/` and
`target/<profile>/deps/`. Cargo links the Rust side against the generated import
libraries (`cargo:rustc-link-lib=dylib=...`).

### Build-time dependencies

- **`icpx`** (Intel oneAPI DPC++ compiler). Resolved via `ONEAPI_ROOT` → default
  install path → `PATH`. The oneAPI environment must be initialized
  (`setvars.bat`) so `icpx`/`ocloc`/`llvm-foreach` are available.
- **oneDNN** — resolved by default from the active oneAPI install
  (`$ONEAPI_ROOT/dnnl/latest`, falling back to the standard install path); no
  Git LFS pull or env var needed. Set `DNNL_ROOT` explicitly to override with a
  different oneDNN install of your own (see `../../README.md`).

### Cargo features

| Feature | Effect on `build.rs` |
|---------|----------------------|
| `sycl` | Compiles the real kernels. **Without it, `build.rs` is a no-op** (no DLL). |
| `mock-kernels` | Compiles only `gpu_runtime.cpp` + `mock_kernels.cpp` stubs (CPU-side logic tests, no real GPU kernels, no AOT). Skips the LGRF DLL. |

---

## Compilation flow

```
[sycl feature on]
  │
  ├─ Main DLL ───────────────────────────────────────────────────────────┐
  │   Phase ① per-TU front-end compile (PARALLEL, NUM_JOBS workers)        │
  │     icpx -fsycl -c -O2 -DBUILDING_DLL -I... <src>.cpp -o <src>.o       │
  │   Phase ② device-link (single)                                        │
  │     icpx -fsycl -shared *.o -o laiath_kernels.dll ... -ldnnl          │
  │     (no AOT — device code stays SPIR-V/JIT)                            │
  └────────────────────────────────────────────────────────────────────────┘
  │
  └─ LGRF DLL (after the main DLL; links the main import lib) ────────────┐
      Phase ① per-TU front-end compile (PARALLEL), TWO object sets:       │
        icpx -fsycl -fsycl-targets=spir64_gen -c <src> -o <src>.o    (AOT) │
        icpx -fsycl -fsycl-targets=spir64     -c <src> -o <src>.jit.o(JIT) │
      Phase ② three concurrent tasks, then host-link:                     │
        ┌ -fsycl-link -Xs "-device lnl ... -doubleGRF"  → lnl AOT object  │
        ├ -fsycl-link -Xs "-device ptl ... -doubleGRF"  → ptl AOT object ╎ concurrent
        └ (spir64 .jit.o set from ① — passed straight to host-link)       │
        → host-link: lnl AOT obj + ptl AOT obj + spir64 .jit.o            │
          → ONE laiath_kernels_lgrf.dll with 3 images                     │
      ──────────────────────────────────────────────────────────────────────┘
```

Per-phase wall-time is printed on every build via
`cargo:warning=kernels: ...` lines — check those to see where time goes on your
machine.

### Parallelism / job count

`build.rs` reads cargo's `NUM_JOBS` (= the `-j` value, defaults to logical core
count, cooperates with the jobserver) as the worker count, falling back to 8.
Per-TU compile parallelism is naturally capped at `min(NUM_JOBS, TU count)`.

---

## Optimizations (why it's built this way)

The dominant build cost is **icpx**, not rustc. Two structural optimizations:

1. **Per-TU parallel compile.** Handing ~40 `.cpp` to a *single* `icpx`
   invocation compiles the translation units **serially** inside one clang
   process (one core busy, the rest idle). Splitting into per-TU `icpx -c` jobs
   across `NUM_JOBS` workers + a single link recovers the idle cores. This is the
   bulk of the main-DLL speedup.

2. **Parallel multi-target AOT for the LGRF DLL.** The LGRF DLL AOT-compiles for
   both ship targets (`lnl`, `ptl`) plus a `spir64` JIT-fallback image. A single
   `-device lnl,ptl` call generates the two device ISAs serially inside `ocloc`;
   splitting into concurrent `-fsycl-link` passes (one per target) and merging
   them at the host-link step parallelizes the AOT — which is otherwise ~90% of
   the LGRF build. The `spir64` JIT image is cheap (no AOT) and is absorbed into
   the parallel window, so it adds almost no wall-time.

**Performance milestones** (clean `cargo build --release -p laiath-kernels
--features sycl`, 16-core box):

| Stage | Wall-time |
|-------|-----------|
| Baseline (single-icpx, serial) | ~738s |
| + main-DLL per-TU parallel (PR #620) | ~413s |
| + LGRF parallel AOT (2-image, lnl+ptl) | ~240s |
| + spir64 JIT-fallback image (3-image, default) | ~263s (**−64% vs baseline**) |

The 3-image variant restores the generic JIT fallback (for any non-lnl/ptl GPU)
while keeping lnl/ptl on AOT; spir64 is largely absorbed into the parallel AOT
window (~+20s). **Both AOT images are runtime-verified on real hardware** — ptl
on the local dev box, lnl on the remote LNL test box (real Lunar Lake): exports identical,
`gpu_elementwise` 8/8, the LGRF turboquant ULT served AOT-fast (0.47s, no JIT
fallback), and an end-to-end Qwen3.6-35B-A3B inference smoke produced coherent
output (MTP speculative decode active) with zero kernel-load errors.

---

## ⚠️ Gotchas (read before touching `build.rs`)

- **`-fsycl-targets=spir64_gen` MUST be on the LGRF `-c` (compile) step.**
  Without it, per-TU compile emits generic `spir64` IR, the link-step AOT finds
  no `spir64_gen` images and **silently skips AOT** → you get a kernel-less
  ~4.7 MB DLL (vs ~25 MB) that **still has identical exports** but JIT-hangs at
  runtime. Identical export symbols do **not** prove the DLL is good — also check
  DLL size and run a GPU test.

- **AOT options go on the LINK step only, never on `-c`.** The per-device
  `-Xs "-device ... -doubleGRF"` belongs to the device-link/AOT pass. Putting it
  on every `-c` would AOT each TU redundantly.

- **doubleGRF requires AOT.** The runtime JIT path does not honor the
  `-doubleGRF` `-options`, so the LGRF kernels must be AOT-compiled at build time.

- **The spir64 JIT-fallback image must NOT use `-fsycl-link`.**
  `-fsycl-link -fsycl-targets=spir64` produces a `sycl-spir64` partial-link
  object that crashes `spirv-to-ir-wrapper` at host-link. The working pattern:
  compile the TUs a *second* time with `-fsycl-targets=spir64 -c` into a separate
  `.jit.o` set and pass those **directly to the host-link** (it emits the JIT
  image inline). Only the lnl/ptl AOT images use `-fsycl-link`.

- **Do not change the AOT target list.** Both `lnl` (Lunar Lake, dev platform)
  and `ptl` (Panther Lake, ship target) images are required — dropping one makes
  that GPU JIT-fall-back and hang. **Do not add `bmg`** (Battlemage) — it is
  never exercised and roughly *doubles* LGRF build time.

- **Keep the source lists explicit — do not `glob` the `sycl/` dir.** Sources
  have ownership: main DLL (`sources`), LGRF DLL (`build_lgrf_dll`'s list),
  `mock-kernels`. A blanket glob would pull LGRF / mock files into the main DLL
  and break it. Adding a new kernel =
  one line in the correct list (it then auto-parallelizes).

- **oneDNN resolution** (see dependencies above) — the default active-oneAPI
  resolution and the `DNNL_ROOT` override must both keep pointing at an oneDNN
  build ABI-matched to the SYCL runtime actually linked, or the engine crashes
  at runtime.

---

## Verifying a build / kernel change

- **Export parity:** `dumpbin /exports` the two DLLs before/after a `build.rs`
  change — the symbol sets must be byte-identical (main DLL and LGRF DLL).
- **DLL size sanity:** a sudden shrink of `laiath_kernels_lgrf.dll` (e.g. ~25 MB
  → ~4.7 MB) means the AOT images are missing (see the `spir64_gen` gotcha).
- **Runtime, PTL:** the local dev box ("Arc B390") is actually **PTL**
  (`intel_gpu_ptl_h`), so it runtime-verifies the **ptl** image only. Run
  `gpu_elementwise_test` and the LGRF ULTs (e.g. `gpu_turboquant_paged_sdp_ult`);
  AOT-served LGRF tests run fast (sub-second), a JIT fallback would be slow.
- **Runtime, LNL:** the **lnl** image can only be runtime-verified on real Lunar
  Lake hardware — the remote box **the LNL test box**. Any change to the LGRF AOT
  image set should be smoke-tested there before ship (`gpu_elementwise_test` +
  `gpu_turboquant_paged_sdp_ult`). The current 3-image build is lnl-verified on
  the LNL test box (exports identical, LGRF ULT AOT-fast at 0.47s, e2e inference smoke
  clean). SSH access + the remote build/verify runbook are environment-specific
  (operator's local runbook), not part of this repo.
- **spir64 fallback present-and-working check:** force the OpenCL backend
  (`ONEAPI_DEVICE_SELECTOR=opencl:gpu`) and run an LGRF test — it should pass but
  run ~100-500× slower (JIT) than the Level-Zero AOT path. Slow-but-correct = the
  spir64 image is present and works; "No kernel named …" = it's missing.
- **Known pre-existing failure:** `tq_sweep_qhpt_32k_m3` in
  `gpu_turboquant_paged_sdp_ult` fails (cossim ≈ −0.076) — a real pre-existing
  numeric bug in the PTL turboquant fused-decode kernel at 32K, **unrelated to
  build orchestration** (fails identically on the pristine baseline). Exclude it
  when checking for regressions; it deserves its own kernel-correctness ticket.

---

## Adding a new kernel

1. Drop the `.cpp` (and any headers) under `sycl/`.
2. Add one line to the correct list in `build.rs`:
   - main DLL → the `sources` Vec,
   - doubleGRF kernel → the `LGRF_SOURCES` const,
   - mock/experimental → the respective feature branch.
3. That's it — the new TU compiles in parallel automatically. No glob, no extra
   wiring.

> **Enforced:** `build.rs`'s `check_source_coverage()` fails the build if any
> `sycl/*.cpp` is left unregistered, so forgetting step 2 can't silently omit the
> kernel from the DLL (it would otherwise build green, then fail at link with an
> unresolved symbol — or at runtime with `No kernel named …`). A file that is
> intentionally `#include`-d into another TU goes in the `KNOWN_NON_TU` allowlist;
> a standalone diagnostic with its own `main()`, built manually via `icpx` and
> deliberately kept out of the DLLs, goes in `STANDALONE_TOOLS`.
