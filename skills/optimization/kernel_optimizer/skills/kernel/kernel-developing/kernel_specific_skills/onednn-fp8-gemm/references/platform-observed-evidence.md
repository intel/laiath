# oneDNN Quantized GEMM — Platform-Observed Evidence (PTL/Xe3 & BMG/Xe2)

Extracted from `SKILL.md` for `onednn-fp8-gemm`.

## Platform-observed evidence (PTL/Xe3 measurements)

Measured on Xe3-PTL as evidence the API patterns deliver real performance — example data,
not targets; re-measure per platform. Per-platform peaks come from the resolved
`skills/HW/<platform>/SKILL.md`.

**Platform context (PTL 12XE, "Arc B390", locked 2100 MHz)**: XMX ~50.4 TFLOPS, XVE ~12.6
TFLOPS, sustained BW ~104-105 GB/s, SLM 192 KB — see `skills/HW/xe3-ptl-12xe-b390/SKILL.md`.

### Implementation matrix (jit:gemm:any vs ocl:ref:any)

Captured on PTL with an older oneDNN (pre-2025.2); the 2025.2+ column reflects the
BF16xFP8 JIT addition (verified on BMG, expected on PTL — always re-verify via
`impl_info_str()`):

| src_dt | wei_dt | dst_dt | scale | impl (older oneDNN) | impl (oneDNN 2025.2+) |
|--------|--------|--------|-------|---------------------|------------------------|
| f16 | f8_e4m3 | f16 | per-N | `jit:gemm:any` | `jit:gemm:any` |
| bf16 | f8_e4m3 | bf16 | per-N | `ocl:ref:any` | `jit:gemm:any` |
| f32 | f8_e4m3 | f32 | per-N | `ocl:ref:any` | `ocl:ref:any` |
| bf16 | bf16 | bf16 | none | `jit:gemm:any` | `jit:gemm:any` |
| f16 | f16 | f16 | none | `jit:gemm:any` | `jit:gemm:any` |

### Measured numbers (M=N=K=4096, PTL)

Percentages are recomputed against the authoritative ~50.4 TFLOPS XMX peak @2100 locked
(older notes said "80.1% of 55T" against a pre-lock spec guess of 55 TFLOPS):

| Configuration | Time/iter | TFLOPS | % of 50.4T peak | Impl |
|---------------|-----------|--------|-----------------|------|
| FP16 x FP16 (baseline) | 3.80 ms | 36.2 | 71.8% | jit:gemm:any |
| **FP16 x FP8 per-N** | **3.12 ms** | **44.1** | **87.5%** | jit:gemm:any |
| **BF16 x FP8 per-N** | TBD | TBD | TBD | jit:gemm:any (oneDNN 2025.2+) |
| ESIMD dequant + BF16 GEMM | 5.54 ms | 24.8 | 49.2% | pipeline |

Key finding: FP16xFP8 is ~22% faster than FP16xFP16 because weight memory traffic halves
(1 byte vs 2 bytes per element).

### ESIMD dequant (BF16 legacy workaround) measurements

Percentages are recomputed against the authoritative ~104-105 GB/s sustained BW
(older notes said "77.7% of 112 GB/s" against a spec-sheet figure):

| Version | Vec width | Time | BW | % of ~104.5 GB/s | Speedup |
|---------|-----------|------|-----|------------------|---------|
| Naive (scalar loop) | 16 | 2.68 ms | 18.8 GB/s | 18.0% | 1.0x |
| Optimized v1 (SIMD) | 64 | 0.63 ms | 80.3 GB/s | 76.8% | 4.3x |
| **Optimized v2** | 128 | **0.58 ms** | **87.0 GB/s** | **83.3%** | **4.6x** |

Pipeline total (optimized dequant + BF16xBF16 matmul): 5.54 ms, 24.8 TFLOPS (49.2% of the
50.4T peak) — still slower than direct FP16xFP8 (44.1 TFLOPS).

### BF16xFP8 JIT status (oneDNN 2025.2+)

With oneDNN 2025.2+, BF16xFP8 per-N uses `jit:gemm:any` directly — same API as FP16xFP8,
no ESIMD workaround needed. Verified on BMG; PTL expected to behave the same with the same
oneDNN version (re-verify via `impl_info_str()`).

### INT4 (U4) block-wise status on PTL — oneDNN 3.11.2 (2026-08-26)

The FP16/U4 pattern below was BMG-verified but is **NOT usable on PTL
(oneDNN 3.11.2, M=4096 N=17408 K=5120, group=32)**: the JIT path
(`jit:gemm:any`) is selected (verbose shows a single `G gemm FHS ...
score:-inf` candidate) but produces garbage output — bf16 in: rel_rms
0.905; f16 in: rel_rms inf (NaN). Small-shape (256^3) runs crash
(0xC0000409) on GPU and CPU (bf16 CPU throws, f16 CPU fast-fail). Same
disease family as the BF16 block-wise FP8 bug — treat **all** block-wise
quantized matmul on PTL as suspect until re-verified, and gate on
correctness, not on `impl_info_str()` (which correctly reports
`jit:gemm:any`).

**Verbose strategy capture (works on Windows, oneAPI 2026.1 dnnl 3.11.2):**
`set ONEDNN_VERBOSE=5,debuginfo=5` — verbose goes to **STDOUT** (not
stderr). Level 5 prints the full kernel-candidate scoring list
(`onednn_verbose,v1,info,gpu,gemm,consider:...score:...`; lowest score =
selected). The `debuginfo=5` JIT .asm dump files are NOT produced by the
oneAPI-packaged build (no JIT-dump support compiled in) — rely on the
candidate/score lines for strategy instead. GTPin 5.0 does not capture
oneDNN's JIT kernels either (only the driver's `default_kernel` probe
enumerates; JIT kernels load via zeModuleCreate and are invisible).

### oneDNN v3.7 (2025.2) known issues — verified on PTL

- **FP16 block-wise: WORKS** — `jit:gemm:any`, rel_rms = 0.0004
- **BF16 block-wise: BROKEN** — selects `jit:gemm:any` but produces garbage output
  (rel_rms ~164). Use FP16 only for block-wise FP8.
- **2D native `{128, 128}` groups**: primitive creation fails, needs oneDNN v3.9+
  (use the repeat_interleave workaround in Pattern 3).

### Roofline (PTL, FP16xFP8 [4096,4096,4096])

- FLOPs 137.44 GFLOP; traffic 83.90 MB (A 33.55 + B 16.78 + scale 0.016 + C 33.55);
  OI ~1638 FLOP/byte; compute-limited against the 50.4 TFLOPS cap; 44.1 TFLOPS = 87.5%.
- ESIMD dequant: traffic 50.33 MB (read 16.78 + scale 0.016, write 33.55); 87.0 GB/s
  achieved vs ~104.5 GB/s sustained cap = 83.3%.

---

## Platform-observed evidence (BMG/Xe2 measurements)

Measured on BMG (Xe2 discrete) as evidence the API patterns deliver real performance —
example data, not targets; re-measure per platform. Per-platform peaks come from the
resolved `skills/HW/<platform>/SKILL.md`.

**Platform context (BMG B70, locked 2600 MHz)**: XMX ~155 TFLOPS (measured 154.9), XVE
~38.7 TFLOPS, sustained BW ~581 GB/s, SLM 160 KB/Xe core — see `skills/HW/bmg-b70/SKILL.md`.
(Older notes in this skill said "135T peak / ~520 GB/s"; the authoritative measured figures
are 155 TFLOPS @2600 locked and ~581 GB/s. Percentages below are recomputed against
155 TFLOPS.)

### Pure C++ ULT (no PyTorch overhead, oneDNN 2025.2)

**FP16 x FP8_E4M3 (per-N scale)** — rel_rms = 0.0002:

| Shape [M,N,K] | Label | Time (ms) | TFLOPS | % of 155T peak | Impl |
|----------------|-------|-----------|--------|----------------|------|
| [512, 4096, 4096] | attn | 0.134 | 128.56 | 82.9% | jit:gemm:any |
| [512, 10240, 4096] | FFN up | 0.384 | 111.94 | 72.2% | jit:gemm:any |
| [512, 4096, 10240] | FFN down | 0.329 | 130.51 | 84.2% | jit:gemm:any |

**BF16 x FP8_E4M3 (per-N scale)** — rel_rms = 0.0034:

| Shape [M,N,K] | Label | Time (ms) | TFLOPS | % of 155T peak | Impl |
|----------------|-------|-----------|--------|----------------|------|
| [512, 4096, 4096] | attn | 0.179 | 95.96 | 61.9% | jit:gemm:any |
| [512, 10240, 4096] | FFN up | 0.509 | 84.30 | 54.4% | jit:gemm:any |

**FP16 x INT4 (U4, block-wise scale + zero-point, blk=64)** — rel_rms = 0.0003:

| Shape [M,N,K] | Label | Time (ms) | TFLOPS | % of 155T peak | Impl |
|----------------|-------|-----------|--------|----------------|------|
| [1, 4096, 2048] | GEMV | 0.009 | 1.80 | memory-bound (not a % of peak) | jit:gemm:any |
| [512, 4096, 4096] | attn | 0.132 | 130.24 | 84.0% | jit:gemm:any |

**FP16 x FP8 + bias** — [512, 4096, 4096]: rel_rms = 0.0128, PASS.

### PyTorch Wrapper (lightx2v_kernel_xpu)

| Shape [M,N,K] | FP16xFP8 | BF16xFP8 | Speedup vs native |
|----------------|----------|----------|-------------------|
| attn [512,4096,4096] | 0.15ms / 112T | 0.20ms / 85T | 4.3-4.7x |
| FFN up [512,10240,4096] | 0.40ms / 107T | 0.55ms / 78T | 3.4-3.9x |
| FFN down [512,4096,10240] | 0.36ms / 119T | 0.48ms / 89T | 3.8-4.2x |

### Key observations

1. **FP16xFP8 is faster than FP16xFP16** due to reduced weight memory traffic (1 byte vs 2 bytes per element)
2. **BF16xFP8 gets JIT on BMG** (oneDNN 2025.2) -- this was ref-only on older oneDNN
3. **INT4 matches FP8 throughput** for compute-bound shapes (512x4096x4096)
4. **GEMV is memory-bound**: only 1.8 TFLOPS for M=1 (memory access dominates)
5. **PyTorch overhead**: ~15-20% reduction vs pure C++ (queue management, tensor validation)

### Roofline (BMG, FP16xFP8 [512,4096,4096])

- FLOPs: 2 * 512 * 4096 * 4096 = 17.18 GFLOPs
- Bytes: A(512*4096*2) + B(4096*4096*1) + C(512*4096*2) = ~25 MB
- Arithmetic intensity: 17.18G / 25M = ~688 FLOPs/byte — compute-bound (ridge point at ~260 FLOPs/byte)
