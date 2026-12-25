# SYCL ESIMD Compilation & Runtime Error Catalog

## Compilation Errors

### `argument unused during compilation: '-doubleGRF'`

**Symptom**: Warning during `icpx` invocation; `-doubleGRF` treated as unknown host flag.

**Cause**: `-doubleGRF` passed as a top-level flag instead of inside the `-Xs` backend string.

**Wrong**:
```bash
icpx source.cpp -fsycl -fsycl-targets=spir64_gen -doubleGRF   # ❌
```

**Fix**:
```bash
icpx source.cpp -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF"   # ✅
```

---

### `invalid explicitly-specified argument for template parameter 'Transposed'`

**Symptom**: Compile error on `lsc_prefetch_2d` call with `config_2d_mem_access` payload.

**Cause**: `lsc_prefetch_2d` does NOT have `Transposed` or `VNNI` template parameters and does NOT accept a payload object. It only has the inline 6-argument ptr form.

**Wrong**:
```cpp
xesimd::lsc_prefetch_2d<half, 16, 8, 1, false, false,  // ❌
    cache_hint::streaming, cache_hint::cached>(payA);
```

**Fix**:
```cpp
xesimd::lsc_prefetch_2d<half, 16, 8, 1,                // ✅
    cache_hint::streaming, cache_hint::cached>(
    A_ptr, surfW, surfH, surfPitch, x_bytes, y_row);
```

---

### `SPIR-V link error: unresolved external symbol`

**Symptom**: SPIR-V backend link failure during AOT compilation.

**Common cause**: Kernel lambda captures a runtime variable used in a conditional that the SPIR-V linker cannot resolve. Example:
```cpp
// BAD: runtime bool captured in kernel
bool use_fast_path = ...; // determined at host runtime
q.submit([=](sycl::handler& h) {
    h.parallel_for(..., [=](auto item) SYCL_ESIMD_KERNEL {
        if (use_fast_path) { ... }  // ← linker may fail on this
    });
});
```

**Fix**: Move branch outside kernel via template:
```cpp
auto run = [&]<bool Fast>() {
    q.submit([=](sycl::handler& h) {
        h.parallel_for(..., [=](auto item) SYCL_ESIMD_KERNEL {
            if constexpr (Fast) { ... }   // ✅ compile-time branch
        });
    });
};
if (use_fast_path) run.template operator()<true>();
else               run.template operator()<false>();
```

---

### `warning: use of deprecated ...` (ESIMD API)

**Cause**: Using old ESIMD API (pre-2024 namespace or function names).

**Fix**: Use `sycl::ext::intel::experimental::esimd` namespace (xesimd) for:
- `lsc_load_2d`, `lsc_store_2d`, `lsc_prefetch_2d`
- `config_2d_mem_access`
- `xmx::dpas`

Old API (deprecated):
```cpp
#include <ext/intel/esimd/memory.hpp>       // old
using namespace sycl::ext::intel::esimd;    // old namespace
```

New API:
```cpp
#include <sycl/ext/intel/experimental/esimd/memory.hpp>   // new
namespace xesimd = sycl::ext::intel::experimental::esimd;  // new
```

---

### Slow compile / AOT phase hangs

**Cause**: IGC optimization for large ESIMD kernels can take 30–120 seconds. This is normal for complex tiled GEMM kernels.

**Not a hang**: Watch for `"Compilation from IR - skipping loading of FCL"` — this is the normal AOT path starting.

**If truly stuck (>5 min)**: Add `-Xs "-device bmg -options '-doubleGRF -vc-codegen-optimize=2'"` to reduce IGC optimization level.

---

## Runtime Errors

### `No kernel named <X> was found` (JIT load failure)

**Symptom**: Program compiles cleanly but crashes at runtime with no kernel message.

**Cause**: Kernel has GRF spill exceeding hardware limit. The AOT binary contains a stub that fails at JIT-link time.

**Diagnosis**: Look for spill warning during compilation:
```
warning: <kernel>: kernel uses 3840 bytes of scratch space for spills/fills
```

**Fix**:
1. Reduce tile size (TM, TN, K_STEP)
2. Reduce number of `config_2d_mem_access` payload objects (each consumes GRF)
3. Reduce double-buffer depth
4. Split kernel into smaller phases

Rule of thumb for BMG with doubleGRF: keep total live GRF usage < 12 KB (leave headroom for compiler temporaries out of 16 KB budget).

---

### GPU device not found at runtime

**Symptom**: `SYCL exception: No GPU device` or empty device list.

**Diagnosis steps**:
```bash
sycl-ls                          # list all SYCL devices
clinfo | grep "Device Name"      # list OpenCL devices
```

**Common causes & fixes**:
| Cause | Fix |
|-------|-----|
| oneAPI env not sourced | Run `setvars.bat` (Windows) or `source setvars.sh` (Linux) |
| Wrong runtime selected | Set `SYCL_DEVICE_FILTER=level_zero:gpu` to force Level Zero |
| Driver not installed | Install Intel GPU driver; check Device Manager (Windows) |
| Running in VM/RDP | Some virtualization blocks GPU passthrough; test on bare metal |
| Multiple GPUs present | Set `ONEAPI_DEVICE_SELECTOR=level_zero:0` to pick specific GPU |

---

### Wrong results / NaN in output

**Symptom**: Correctness check fails; NaN or wildly wrong values in output matrix.

**Checklist**:
1. **NaN check first**: Never compute rel_error with NaN denominator — it silently passes. Check `std::isnan` before error computation.
2. **Input data**: All-zero input is valid but hides bugs. Use random non-zero data (scale ~0.01f) to expose issues.
3. **VNNI**: Ensure B-matrix loaded with `VNNI=true` for DPAS. Loading B without VNNI gives wrong results silently.
4. **Buffer indexing**: Double-buffer prologue must load into `buf=0`; verify even/odd alternation is correct.
5. **Boundary**: If M, N, K are not multiples of tile size, out-of-bounds loads return 0 (hardware clamps), but stores to out-of-bounds addresses corrupt memory.
6. **surfWidth**: Must be in **bytes** minus 1, not elements minus 1: `surfW = cols * sizeof(T) - 1`.

---

### Performance regression after recompile

**Symptom**: Same source, different TFLOPS between runs.

**Causes**:
1. **Thermal throttling**: GPU temperature too high → frequency drops. Let GPU cool; use `intel_gpu_top` to monitor freq.
2. **No warmup**: First 10–20 kernel launches are slower (JIT cache miss, GPU frequency ramp-up). Always warmup ≥ 20 iters before timing.
3. **Background load**: Other GPU processes (display, video decode) consume EU resources. Close other GPU workloads.
4. **Driver/OS power state**: GPU may be in low-power state. The 5-second pre-sleep allows frequency to stabilize.

---

### `Compilation from IR - skipping loading of FCL`

**This is NOT an error.** It is informational: the AOT path (SPIR-V → ISA via IGC) is being used directly without going through the Front-end Compiler (FCL). Expected output for `spir64_gen` target.

Normal full success output:
```
Compilation from IR - skipping loading of FCL
Build succeeded.
```

---

## Plain-SYCL traps in large persistent kernels (IGC 2.2x–2.38, DPC++ 2025.x–2026.1, B70)

Seen while writing the decode megakernel (`kernel_specific_skills/megakernel-decode/`,
2026-10/11). Each one was root-caused; symptom → cause → fix.

| symptom | cause | fix |
|---|---|---|
| wrong SLM addresses | `reduce_over_group` + two permuted SLM stores in one loop miscompiled | store the natural order first, permute in a second pass |
| `UR_RESULT_ERROR_DEVICE_LOST` | `joint_matrix_copy` / joint_matrix coordinate apply | `get_wi_data` with the documented layout (lane = column, element i = row i); with IGC 2.38, where element access does not build, inline vISA DPAS + IGC 2D block-load builtins (as sycl-tla's arch primitives) |
| `DEVICE_LOST` | an if/else chain choosing a staging source pointer | the same selection as a ternary |
| ~16 µs on the critical path | `sycl::cos/sin/pow` with arguments ~32768 take slow paths | precomputed table |
| +3–5 µs for 64-bit keys | int64 arithmetic is emulated on Xe2 | 32-bit keys / two passes |
| thousands of serialized atomics | `atomic_ref::load` lowers to an RMW (`atomic_or`) | L1-uncached plain load (`annotated_ptr` + `read_hint<cache_control<uncached, L1>>`) for broadcast reads. Counter-example: the `annotated_ptr` hint was lost when the pointer passed through the generic address space in another full kernel (stale L1, stuck counter); there an explicit LSC UC load builtin worked — keep the pointer global and check the ISA |
| `group_barrier` stalls on loads in flight | it emits `fence.ugm` (global ordering) | SLM-only `__spirv_ControlBarrier(Workgroup, Workgroup, AcquireRelease \| WorkgroupMemory)` where no global ordering is needed |
| ~170 GRF of spills | per-layer pointers read from a global table inside the kernel | pass them by value as kernel arguments |
| ±3–10% from unrelated edits | code layout: position of never-executed code, kernel-argument size (+12 B → +10 µs), two big kernels in one device image | one translation unit (device image) per kernel kind × dtype; sample layouts for A/B |
| device-scope clock unsupported on B70 | — | `ext::oneapi::experimental::clock<clock_scope::sub_group>()` (~2.8 GHz, 64-bit) |
| private-memory arrays (scratch traffic) in a reduction over peer words | runtime (dynamic) indexing into an array of words, e.g. `w[peer]` inside the add loop | fixed-index registers: unroll over peers / rotate four registers, keeping the same fixed add order (reported in the second megakernel family's TP4 all-reduce; not reproduced by us) |
| a "spill-free" dump that is not the code that runs | IGC can dump a spilling allocation and a retry with the same kernel name and GRF count | bind the dumped ISA to the zebin's selected code; `private_size` ≠ spill (see `hw-profile-and-asm-analysis/references/isa-gates-for-sync-kernels.md`) |
