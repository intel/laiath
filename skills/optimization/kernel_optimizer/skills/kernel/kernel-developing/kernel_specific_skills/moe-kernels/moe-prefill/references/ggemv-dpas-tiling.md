# GGEMV DPAS Tiling: Grouped GEMV with Xe2 Matrix Engine

## Context

GGEMV (Grouped GEMV) handles experts with ≤64 tokens in MoE prefill. Unlike decode
GEMV (scalar dot products), GGEMV uses DPAS (Dot Product Accumulate Systolic) for
matrix-matrix multiply, exploiting the Xe2 systolic array.

## Tiling Configuration

| Parameter | Symbol | Value | Meaning |
|-----------|--------|-------|---------|
| DPAS M | - | 8 | Systolic array M dimension |
| DPAS N | - | 8 | Systolic array N dimension |
| M tiles | MS | 4 | Tiles along M dimension (4×16=64 max tokens) |
| N tiles | NS | 4 | Tiles along N dimension (4×8=32 output cols) |
| K block | BS | 128 | K-dimension chunk (matches GPTQ group_size) |
| Vector length | N | 32 | Output columns per work-item |
| Max M | MAX_M | 64 | Hard limit on tokens per GGEMV launch |

## DPAS Operand Layout

```cpp
// DPAS<8,8>: acc[8×8] += A[8×16] × B[16×8]
// A = input tile:  16 tokens × 16 K-elements → simd<fp16, 256>
// B = weight tile: 16 K-elements × 8 N-cols  → simd<fp16, 128>
// acc = output:    16 tokens × 8 N-cols       → simd<float, 128>

acc = dpas<8, 8, float, float, fp16, fp16>(acc, b_tile_256, w_tile_128);
```

Note: DPAS Usage 2 (transposed layout) — A operand is the "B" positional argument
with 256 elements (16×16), weight is the "A" positional argument with 128 elements (16×8).

## GRF Budget (doubleGRF: 256 GRF max)

| Component | Count | Size (GRF) | Notes |
|-----------|-------|------------|-------|
| Accumulators | MS×NS = 16 | 128 | 16 × 128 floats = 2048 float32 |
| B tiles (input) | MS = 4 | 32 | 4 × 256 fp16 = 1024 elements |
| Scale loads | NS = 4 | 16 | 4 × 32 fp16 per K-block iteration |
| Temporaries | - | 8 | Dequant intermediates |
| **Total** | | **184** | 72 GRF headroom from 256 limit |

This is why doubleGRF is required — standard GRF (128 GRF) cannot hold 184 registers.

## Weight Loading: 2D Surface Loads

```cpp
// Load 8×32 packed uint8 via 2D block load
// = 256 bytes = 512 INT4 weights = 16 K × 32 N tile
auto w_raw = lsc_load_2d<uint8_t, 8, 32, DataSize::Default, CacheHint::Cached,
                          CacheHint::Cached>(w_surface_ptr, w_surface_desc);
```

2D loads are critical for DPAS efficiency — they fetch a rectangular tile in one
instruction, matching the DPAS operand shape.

## Scale Access: Strided Gather

GGEMV scales use non-transposed layout `[E, 2*N, K/GS]`. Each work-item needs
N=32 scale values from different N positions at the same K/GS index:

```cpp
// Byte offsets: stride = nblocks * sizeof(fp16) between consecutive N positions
simd<uint32_t, N> scl_byte_off = simd<uint32_t, N>(0, 1, ..., N-1) * (nblocks * sizeof(fp16));
auto scales = gather<fp16, N>(scale_base + block_idx * sizeof(fp16), scl_byte_off);
```

This strided gather is less efficient than contiguous block_load but unavoidable
given the non-transposed layout needed for decode GEMV compatibility.

## Why Not Use oneDNN for All Sizes?

| Factor | GGEMV (≤64 tok) | oneDNN (>64 tok) |
|--------|-----------------|-------------------|
| JIT overhead | None (compiled) | ~500ms first call |
| Launch overhead | 1 SYCL submit | 3+ internal kernels |
| Occupancy | Good at small M | Poor at M<64 |
| Peak TFLOPS | ~17T at M=512 | ~136T at M=8192 (host wall time; superseded, not credible) |

At M≤64, GGEMV's lower overhead dominates. At M>64, oneDNN's optimized tiling wins.
