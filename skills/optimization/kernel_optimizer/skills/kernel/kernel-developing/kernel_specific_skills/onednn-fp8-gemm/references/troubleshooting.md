# oneDNN Quantized GEMM Troubleshooting

## Reference Fallback Detection

### Symptom: Extremely slow performance (10-100x expected)

**Check**: Print the implementation string after creating the primitive descriptor:
```cpp
auto pd = dnnl::matmul::primitive_desc(eng, a_md, b_md, c_md, attr);
printf("impl: %s\n", pd.impl_info_str().c_str());
```

- `jit:gemm:any` = optimized JIT kernel (good)
- `ocl:ref:any` = reference fallback (bad)

### Common causes of ref fallback

1. **Using `set_scales()` instead of `set_scales_mask()` for FP8 per-N**:
   ```cpp
   // BAD: forces ref fallback
   attr.set_scales(DNNL_ARG_WEIGHTS, 2, {}, dt::f32);

   // GOOD: enables JIT
   attr.set_scales_mask(DNNL_ARG_WEIGHTS, 2);
   ```
   Rule:
   - FP8 **per-N**: Always use `set_scales_mask()` (implicit f32) → JIT kernel
   - FP8 **block-wise**: Use `set_scales()` with mask=3, groups={block_k,1}, `dt::f32` → JIT kernel
   - INT4 **block-wise**: Use `set_scales()` with mask=3, groups={block_size,1}, `dt::f16` → JIT kernel

2. **Missing `set_fpmath_mode`**: While not always strictly required, enabling it ensures
   the JIT compiler has maximum flexibility:
   ```cpp
   attr.set_fpmath_mode(dnnl::fpmath_mode::any, true);
   ```

3. **FP32 output dtype**: JIT kernels only support f16/bf16 output for FP8 inputs.
   Using f32 output forces ref fallback.

4. **Unsupported scale configuration**: Per-tensor (mask=0) or per-K (mask=1) may not
   have JIT support for all dtype combinations. On older oneDNN (pre-2025.2), BF16xFP8
   per-N also fell back to `ocl:ref:any` (JIT added in 2025.2+).

### Unsupported data type combination

**Symptom**: `dnnl::error` exception at primitive creation (`status=invalid_arguments`)

**Solution**: Check supported combinations by catching the error:
```cpp
try {
    matmul_pd = matmul::primitive_desc(eng, a_md, b_md, c_md, attr);
} catch (const dnnl::error& e) {
    printf("Unsupported: %s\n", e.what());
}
```

## API / Scale Mistakes

### Wrong scale mask

**Symptom**: Incorrect results or dimension mismatch error

**Problem**: Using `mask=1` (per-K) instead of `mask=2` (per-N) for per-output-channel scaling

**Correct**:
```cpp
// For B[N,K] with per-output-channel (per-N) scale
attr.set_scales_mask(DNNL_ARG_WEIGHTS, 2);  // bit 1 = dim 1 of logical [K,N]
```

### Wrong format tag for transposed weights

**Symptom**: Incorrect results or segfault

**Problem**: Using `format_tag::ab` for transposed B[N,K]

**Correct**:
```cpp
// B stored as [N,K], logical shape [K,N]
auto b_md = memory::desc({K, N}, memory::data_type::f8_e4m3,
                          memory::format_tag::ba);  // <-- ba, not ab
```

### Missing scale argument at execution

**Symptom**: Incorrect results (scales not applied)

**Problem**: Forgot to pass scale memory in execute args

**Correct**:
```cpp
matmul_prim.execute(strm, {
    {DNNL_ARG_SRC, a_mem},
    {DNNL_ARG_WEIGHTS, b_mem},
    {DNNL_ARG_DST, c_mem},
    {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, scale_mem},  // <-- Don't forget!
});
```

### Scale dimension mismatch

**Symptom**: Runtime error or crash

**Problem**: Scale tensor has wrong shape

**Correct**:
```cpp
// Per-N scale for B[N,K] → scale shape is [N]
auto scale_md = memory::desc({N}, memory::data_type::f32, memory::format_tag::a);
```

## Known oneDNN v3.7 (2025.2) Issues

### BF16 block-wise FP8 produces garbage output

**Symptom**: `jit:gemm:any` selected but output is completely wrong (rel_rms ~164)

**Problem**: Known oneDNN v3.7 (2025.2) bug. BF16 block-wise FP8 selects the JIT kernel but produces incorrect results.

**Solution**: Use FP16 only for block-wise FP8. BF16 block-wise is broken on v3.7.

### 2D block-wise scale `{128, 128}` fails at primitive creation

**Symptom**: `dnnl::error` at `matmul::primitive_desc()` — "could not create a primitive descriptor"

**Problem**: True 2D block-wise scales with `groups={128, 128}` are not supported on oneDNN v3.7 (2025.2). Requires oneDNN v3.9+.

**Workaround**: Use 1D block-wise `groups={128, 1}` with expanded scales:
```python
# Expand compact [K//128, N//128] → [K//128, N] via repeat_interleave
scales_1d = scales_compact.repeat_interleave(128, dim=1).contiguous()
```

## Correctness Issues

### High quantization error

**Symptom**: rel RMS error > 1% or many outliers

**Possible causes**:
1. **Outlier weights**: A few extreme values dominate the scale
   - Solution: Use per-channel quantization (which we're doing)
2. **Wrong dequant formula**: scale applied incorrectly
   - Verify: `B_dequant = scale * B_fp8` (scale multiplied, not divided)
3. **FP8 overflow**: Original values exceed ±448
   - Solution: Check input weight distribution

### NaN in output

**Symptom**: NaN values in GPU output

**Possible causes**:
1. **Scale = 0**: Causes division by zero in quantization
   - Solution: Use `scale = max(amax / FP8_MAX, epsilon)`
2. **Inf in FP8**: Corrupted FP8 data
   - Solution: Check quantization clipping to ±448

## Build Errors

### "cannot find -ldnnl"
- Install `onednn_devel`: `pip install onednn_devel==2025.2.0`
- Check library path: `<conda_env>/Library/lib/dnnl.lib`
- Add `-L"<conda_env>/Library/lib"` to compile command

### "dnnl.hpp not found"
- Headers come from torch's include dir: `<conda_env>/Lib/site-packages/torch/include`
- Add `-I"<torch_include>"` to compile command
- Alternative: install `onednn_devel` which puts headers in `<conda_env>/Library/include`

### Wrong SYCL target / device flag
```bash
# Correct (per resolved platform — Xe3/PTL vs Xe2/BMG):
-fsycl-targets=spir64_gen -Xs "-device <ptl|bmg>"

# Wrong:
-fsycl-targets=intel_gpu_ptl  # Invalid target string
```

### ur_api.h conflicts
- Conda's Python env ships its own `ur_api.h` that conflicts with oneAPI's version
- Solution: create a shim header that includes the compiler's version (see kernel_xpu_integration skill)

## Runtime Errors

### "No SYCL GPU device found"
- Check Intel GPU driver: `sycl-ls` should show the GPU
- Ensure oneAPI runtime is loaded: run `setvars.bat` first
- Check `SYCL_DEVICE_FILTER=gpu` if set

### Segfault in matmul execute
- Verify all device pointers are valid (allocated with `sycl::malloc_device`)
- Ensure host-to-device copies completed (`queue.wait()` before execute)
- Check buffer sizes match memory descriptors (especially for INT4: N*K/2 bytes)

### BF16 on older oneDNN
- oneDNN versions before 2025.2 may not have JIT for BF16xFP8
- Workaround: use ESIMD dequant to BF16 + BF16xBF16 matmul pipeline
- Or upgrade to oneDNN 2025.2+

## Performance Checklist

**Symptom**: Performance lower than expected

**Checklist**:
1. ✅ Using FP16 I/O (not BF16/FP32)?
2. ✅ Using `set_scales_mask` (not `set_scales`) for FP8 per-N?
3. ✅ Warmup iterations before timing?
4. ✅ Using in-order queue for proper synchronization?
5. ✅ Pre-sleep for frequency stabilization?
6. ✅ Check for memory allocation failures (OOM on iGPU)?
7. ✅ Compare against the resolved platform peak from `skills/HW/<platform>/SKILL.md` (not a generic Xe peak)?

## Memory Layout Gotchas

### Weight storage: [N,K] physical, [K,N] logical
The `format_tag::ba` tells oneDNN that the physical layout is transposed from the logical shape.
- Logical shape in descriptor: `{K, N}`
- Physical storage: `[N, K]` (each row = one output channel)
- This is the standard weight layout for per-N quantization

### INT4 packing
- Two U4 values per byte: even index = low nibble, odd index = high nibble
- Buffer size: `N * K / 2` bytes
- K must be even (or padded to even)

### Scale memory for INT4
- Shape: `[n_groups, N]` where `n_groups = K / block_size`
- Layout: `format_tag::ba` (physical `[N, n_groups]`, logical `[n_groups, N]`)
- Dtype: `dt::f16` (not f32!)

## Debug Checklist

```cpp
// 1. Print implementation
printf("Impl: %s\n", matmul_pd.impl_info_str());

// 2. Print scale mask
printf("Scale mask: %d\n", scale_mask);

// 3. Verify dimensions
printf("A: [%d, %d], B logical: [%d, %d], C: [%d, %d]\n",
       M, K, K, N, M, N);
printf("Scale: [%d]\n", N);

// 4. Check for ref impl
if (impl.find("ref") != std::string::npos) {
    printf("WARNING: Using slow reference implementation!\n");
}

// 5. Verify scale values
printf("Sample scales: [%.4f, %.4f, %.4f]\n",
       scales[0], scales[1], scales[2]);
```
