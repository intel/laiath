# LAIATH SYCL Kernel Development Skill

Development patterns for writing, testing, and validating SYCL GPU kernels on Intel Xe2 iGPU (Arc 140V / Lunar Lake) for LLM inference.

---

## Quick Reference

### Build Command
```bash
export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
# Standard SYCL (current kernels)
cargo build --features sycl --release
# For ESIMD kernels (future)
icpx kernel.cpp -o kernel.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device lnl -options -doubleGRF"
```

### Test Commands
```bash
# Per-kernel function test
cargo test -p laiath-kernels --features sycl --release --test gpu_elementwise_test -- --nocapture --test-threads=1
# PyTorch validation (15 tests)
cargo test -p laiath-kernels --features sycl --release --test pytorch_reference_test -- --nocapture --test-threads=1
# E2E forward test
cargo test -p laiath-core --features sycl --release --test e2e_forward_test -- --nocapture --test-threads=1
```

---

## Kernel Architecture Pattern

Every kernel follows the same 4-layer stack:

```
CPU Reference (Rust, f64)     — laiath-core/src/reference/*.rs
  ↓ validates
SYCL Kernel (C++)              — laiath-kernels/sycl/*.cpp
  ↓ called via
FFI Binding (Rust unsafe)      — laiath-kernels/src/*.rs
  ↓ declared in
FFI Header (C)                 — laiath-kernels/sycl/ffi.h
```

### Adding a New Kernel
1. Write CPU reference in `reference/` module (f64 precision, naive correctness)
2. Write SYCL kernel in `sycl/` directory
3. Add `extern "C" LAIATH_API` entry point in the .cpp file
4. Declare in `ffi.h`
5. Add Rust `unsafe extern "C"` binding in `src/*.rs`
6. Register in `build.rs` if new .cpp file
7. Write function test (`gpu_*_test.rs`)
8. Write PyTorch validation test (`pytorch_reference_test.rs`)

### Hardware Constants (Arc 140V / LNL Xe2)
```
XE Cores:        8
EUs per core:    8
Threads per EU:  8
Total HW threads: 512
WARP_SIZE:       16 (sub-group size)
Memory BW:       ~90 GB/s (LPDDR5x, shared with CPU)
SLM per core:    64 KB
GRF per thread:  16 KB (doubleGRF)
```

### Kernel Dispatch Pattern
```cpp
// Standard: one work-group per output row, WARP_SIZE threads per group
q.submit([&](sycl::handler& h) {
    h.parallel_for(
        sycl::nd_range<1>(nrows * WARP_SIZE, WARP_SIZE),
        [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(16)]] {
            kernel_fn(args..., item);
        });
}).wait();
```

### Warp Reduction Pattern
```cpp
// Sum reduction across 16 threads
float sum = partial;
#pragma unroll
for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    sum += sycl::permute_group_by_xor(sg, sum, offset);
}
// After reduction: all threads have the same sum value
```

---

## Engine integration traps (prefill kernels, B70, 2026-12)

Kernel design is kernel_optimizer's (see its skill index); these are the engine-side traps of putting a
kernel into this tree.

- **Register every new `sycl/*.cpp` in a `build.rs` list.** An unregistered file builds locally from a stale
  object and fails a clean build (a draft PR build failed this way).
- **256-GRF kernels go in the LGRF DLL** (the AOT satellite built by `build.rs`), not the main DLL: the main
  DLL's `-fsycl-link` JIT image drops `grf_size<256>` and the kernel spills. Resolve the LGRF entry from the
  routed TU by dlsym with a fallback to the old kernels; check numGRF / spill in the IGC dump.
- **CRLF files** (`onednn.rs`, `layers/gdn.rs` among others): edit with `newline=""` (Python) and keep `\r\n`;
  a text-mode edit converts the whole file. Check line endings before a PR.
- **FFI argument order**: a swapped pair (x, w) read out of bounds; symptom ~260 s hang, then DEVICE_LOST at
  the first sync. A ctypes harness against the built shared library finds it in minutes.
- A copied `target/` still rebuilds all SYCL (~20 min under load); develop in a standalone harness (one-kernel
  AOT ~15 s) and integrate last. A second cargo invocation (e.g. `laiath-api`) reruns the kernel build.
- **Env switch per change**: default = new path, `0` = old path, documented with the change
  (`skills/debug/laiath_env_flag_reference/SKILL.md`); A/B and quality references use the switch.
- Kernels whose header is included by several TUs: anonymous namespace (internal linkage) or ODR link errors.

## Validation Rules (MANDATORY)

1. **Every kernel must have PyTorch ground truth validation** before being marked complete
2. GPU-vs-CPU tests are necessary but NOT sufficient (both can have same bug)
3. Kernel validation gate hook blocks task completion if any kernel lacks PyTorch test
4. bf16 tolerance: max_err < 0.01 (model runs in bfloat16)
5. f32 tolerance: max_err < 1e-5 (numpy/CPU reference)
6. Always check NaN BEFORE comparing thresholds

---

## GGUF Quantization Formats

| Format | Block Size | Bytes/Block | Elements/Block | Use Case |
|--------|-----------|-------------|----------------|----------|
| Q4_0 | 18 | 18 | 32 | Simple 4-bit |
| Q4_K | 144 | 144 | 256 | MoE gate/up (8 sub-blocks, 6-bit scales) |
| Q5_K | 176 | 176 | 256 | MoE down (same + 5th bit in qh) |
| Q6_K | 210 | 210 | 256 | LM head only |
| Q8_0 | 34 | 34 | 32 | Projections, embeddings |

### Q4_K Scale Decode (bug-prone!)
```cpp
// Sub-blocks 0-3: straightforward
sc[j] = scales[j] & 63;  mn[j] = scales[j+4] & 63;
// Sub-blocks 4-7: high bits from different bytes
sc[j] = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4);
mn[j] = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4);
```

### Q4_K/Q5_K Nibble Layout
```
qs[chunk*32 + l]:
  low nibble  → sub-block 2*chunk, element l
  high nibble → sub-block 2*chunk+1, element l
NOT adjacent elements!
```
