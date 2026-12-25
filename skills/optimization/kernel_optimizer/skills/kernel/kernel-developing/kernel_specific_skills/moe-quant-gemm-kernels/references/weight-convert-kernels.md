# Weight convert kernels — fused SIMD, one launch per tensor

Four formats need on-the-fly conversion before oneDNN can ingest them:

| Source format | Target (oneDNN) | Why |
|---|---|---|
| Q4_0 | u4 interleaved | Different nibble packing |
| Q4_K | fp16 | `min` term inexpressible in oneDNN attr |
| Q5_K | fp16 | `min` term + qh expansion |
| Q6_K | s8 | (ql\|qh<<4) − 32 ∈ [-32, 31] + 32-group scale (EXACT; Q6_K is symmetric, no min) |

int4_gs128 and Q8_0 are native to oneDNN; no convert needed.

## Critical: one launch per tensor, not per expert

For a MoE with E=256 experts, a per-expert convert loop launches up to 2·E =
512 kernels per iteration (up_gate + down). On Windows SYCL each launch costs
~10 µs, so the convert floor is ~5 ms before any DRAM movement. Switching to
**one launch covering all E·R rows** cuts convert time 7× on Q4_K (50 ms → 7 ms
at M=200 in our ULT).

```cpp
// WRONG — per-expert
for (int e = 0; e < NUM_EXPERTS; e++) {
    convert_q4k_to_fp16(q,
        w13.ql + e * R * (K/2), ..., w13.scratch_fp16 + e * R * K,
        R, K);
}
// RIGHT — one launch for the whole w13 tensor
convert_q4k_to_fp16(q,
    w13.ql, w13.scale, w13.min_, w13.scratch_fp16,
    NUM_EXPERTS * R, K);
```

## Thread tile sizing

VL=512 halfs per thread, GPTH=32 groups (for Q4_0) or 16 groups (smaller-K
rows) per thread. Scales with row length:

```cpp
if (groups_per_row >= 32) GPTH=32;   // HIDDEN=2048/32 = 64 groups → 2 threads/row
else if (groups_per_row >= 16) GPTH=16;
else GPTH=8;
```

## Q4_0 → interleaved u4 repack

Q4_0 layout per 32-elem group: 16 bytes where `byte k.lo = elem[k]` and
`byte k.hi = elem[k+16]` (k=0..15). oneDNN u4 expects `byte j.lo = elem[2j]`,
`byte j.hi = elem[2j+1]`. Per group:

- out[j=0..7]  = (lo[2j] from byte[2j].lo) | (lo[2j+1] from byte[2j+1].lo) << 4
- out[j=8..15] = (hi[2j-16] from byte[2(j-8)].hi) | (hi[2j-15] from byte[2(j-8)+1].hi) << 4

Fused SIMD implementation in `assets/dense/dense_quant_gemm.cpp` → `convert_q40_repack`.

## Q4_K → fp16 dequant

`w = scale[g] * nib − min[g]` per 32-elem group. ql is already interleaved
(byte j contains elem[2j] low, elem[2j+1] high). Per-thread:

```cpp
simd<uint8_t, VL/2> ql_data = block_load<uint8_t, VL/2>(qlp);
simd<fp16, VL> w;
for (int c = 0; c < VL/2/64; c++) {
    auto p = ql_data.select<64, 1>(c * 64);
    w.select<64, 2>(c*128 + 0) = p & 0x0F;        // lo
    w.select<64, 2>(c*128 + 1) = (p >> 4) & 0x0F; // hi
}
// Per 32-elem group: multiply by scale, subtract min
for (int g = 0; g < VL/32; g++) {
    fp16 sc = scales[g], mn = mins[g];
    w.select<32, 1>(g*32) = w.select<32, 1>(g*32) * sc - mn;
}
```

## Q5_K → fp16 dequant (pre-shuffled qh)

Q5_K adds an extra bit per element from qh. The qh is pre-shuffled on host
(per `gemv-gguf-quant` skill) so each 64-byte chunk stores 8 bit-planes of 64
contiguous elements stride-1. The dequant adds `qh_bit << 4` before applying
scale and min:

```cpp
simd<uint8_t, 64> qh_data = block_load<uint8_t, 64>(qhp);
for (int bit = 0; bit < 8; bit++) {
    simd<uint8_t, 64> ext = (qh_data >> bit) & 1;  // bit-plane extract
    simd<fp16, 64> ef = ext;
    w.select<64, 1>(bit * 64) += ef * (fp16)16.0f; // contiguous stride-1
}
// then scale·val - min
```

## Q6_K → signed int8 merge (EXACT; Q6_K is symmetric — no min)

GGML Q6_K is symmetric about zero: `q = uval − 32 ∈ [-32, 31]`, `w = scale · q`
(see `ggml-quants.c :: dequantize_row_q6_K`). The oneDNN path merges ql (4 bit)
\+ qh (2 bit) into a uint8 in [0,63], reinterprets as int8, then subtracts 32
→ signed [-32, 31], stored in the scratch as s8. oneDNN reads it as signed
with K-grouped fp16 scale. This is bit-exact w.r.t. the GGML reference.

```cpp
simd<uint8_t, VL/2> ql_data = ...;
simd<uint8_t, VL> w;  // unsigned 0..63 before subtract
// nibble unpack
for (int c = 0; c < VL/2/64; c++) {
    auto p = ql_data.select<64, 1>(c * 64);
    w.select<64, 2>(c*128 + 0) = p & 0x0F;
    w.select<64, 2>(c*128 + 1) = (p >> 4) & 0x0F;
}
// pre-shuffled 2-bit field planes in qh (128 B per 512 elems, 4 planes stride-1)
simd<uint8_t, 128> qh_data = ...;
for (int p2 = 0; p2 < 4; p2++) {
    simd<uint8_t, 128> ext = (qh_data >> (2*p2)) & 3;
    w.select<128, 1>(p2 * 128) += ext << 4;  // 4..5 bit slot
}
// Reinterpret as int8 and subtract 32 → signed [-32, 31]. oneDNN reads as s8.
auto w_as_s8 = w.bit_cast_view<int8_t>();
simd<int8_t, VL> s = w_as_s8 - (int8_t)32;
block_store<int8_t, VL>(dst_as_s8, s);
```

Full impl available at `assets/moe_common_gguf.h` → `convert_q6k_to_s8`
(old name `convert_q6k_to_u8` remains as a backward-compat wrapper that
produces the same s8 byte pattern).

## Performance

Measured throughput on BMG doubleGRF, benchmark driver at
NUM_EXPERTS=256, K∈{HIDDEN=2048, INTERMEDIATE=512}, R∈{FUSED_IM=1024, HIDDEN=2048}:

| Converter | One-launch ms (w13 + w2) | Effective GB/s |
|---|---:|---:|
| convert_q40_repack | ~5-7 ms total | ~50 GB/s (DRAM streaming) |
| convert_q4k_to_fp16 | ~7 ms | ~45 GB/s (read 67 MB + write 536 MB fp16) |
| convert_q5k_to_fp16 | ~7 ms | similar |
| convert_q6k_to_s8 | ~7 ms | similar |

All constant vs M — the convert depends only on NUM_EXPERTS, R, K, not
on per-iteration token count. It's the same DRAM streaming cost each iter.

## Device-side expert filtering

If only a subset of experts is active per iteration, converting only active
experts (still one launch) saves DRAM bandwidth:

```cpp
// Kernel receives a device-side array of active_expert_ids[num_active]
// Each thread maps its tid to (active_slot, row_in_expert) instead of
// (flat_row). Launch count = num_active * rows_per_expert * chunks_per_row.
```

This helps at low M where most experts get 0 tokens. Our ULT's variant A
uses this — see `moe_onednn_ggemv_q40_ult.cpp` → `convert_active_weights`.
