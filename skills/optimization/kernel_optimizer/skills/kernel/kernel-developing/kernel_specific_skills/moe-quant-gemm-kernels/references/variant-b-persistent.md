# Variant B — XeTLA-style persistent GEMM

Single persistent kernel per MoE GEMM. All experts processed in one launch.
Pattern lifted from `build_xetla.cpp` in the MOE_grouped working directory.

## Scheduler outline

```cpp
for (int group_id = ...; group_id < total_tiles; group_id += group_range) {
    // 1. decode which expert owns this group_id using cumsum + ballot
    load rows[LOAD_EXP=8] and tiles[LOAD_EXP] prefix sums
    load_start = cbit(ballot(group_m_id >= cs_tiles));
    eid = i_base + load_start;
    // 2. compute this WG's tile origin (start_y in rows, start_x in cols)
    // 3. run DPAS inner loop over K for this tile
    // 4. atomic_update<add>(atomic_buf, 1) to steal next group_id
    group_id = old + group_range;
}
```

## Inner DPAS tile

`wg_tile_m=64, wg_tile_n=32, sg_tile_m=16, sg_tile_n=8`. MS=4, NS=4.
One sub-group per work-group (doubleGRF mode, 2048-float accumulator fits in
128 GRF). K step = 16 halfs per DPAS (one half of a GS=32 group); 2 steps per
group.

## Per-format dequant inside inner loop

The template parameter `QFmt` selects the dequant path. The B tile (wg_tile_n
rows × 32 K-elems per group) is built in registers before DPAS:

- **int4_gs128 / Q4_0** (two half-nibbles per group × 16 B): byte lsc_load_2d
  `<u8, 16, 32, 1>`, then for `half in {0,1}`: select LOW vs HIGH nibble,
  apply scale, feed DPAS.
- **Q4_K**: same as int4 but dequant formula is `scale·nib − min` (scalar
  subtract after SIMD multiply).
- **Q5_K**: ql nibble + 1-bit qh plane. qh is pre-shuffled so 64 B holds 8
  bit-planes of 64 contiguous elements each. Extract bits with scalar loop
  per row — **this is the current bottleneck (~4 TF only)**.
- **Q6_K**: ql nibble + 2-bit qh field. qh pre-shuffled, 128 B covers 4
  field-planes of 128 contiguous elements. Same scalar-extract limitation.
- **Q8_0**: 32 B per group, direct int8 → fp16 conversion, one scale multiply.

## Q5_K / Q6_K SIMD opportunity

The current inner loop has this per-row scalar:

```cpp
for (int c = 0; c < BS; c++) {
    int ovr = c_off + c, b = ovr/64, p = ovr%64;
    add5[c] = ((qh_row[p] >> b) & 1) << 4;
}
```

With the pre-shuffled layout each bit-plane is contiguous, so a SIMD pattern
like:

```cpp
// bit-plane b covers elements [b*64 .. b*64+63] contiguously after shuffle
simd<uint8_t, 64> plane = qh_row;                // 64 bytes = 64 bits × 8 planes
#pragma unroll
for (int b = 0; b < 8; b++) {
    auto bit = (plane >> b) & (uint8_t)1;
    w_bits.template select<64, 1>(b * 64) = bit << 4;
}
```

…should lift Q5_K / Q6_K from ~4 TF to the ~25-30 TF range (matching Q4_K).
Implementation detail: the B tile in the XeTLA pattern is laid out as 32 rows
× 32 K-elems per group; the bit-extract has to align with that. Non-trivial
but self-contained.

## Persistent scheduler cost

320 wgs (on 20 Xe cores × 16 = 320) start up concurrently; each wg iterates
`total_tiles / 320` tiles. Launch overhead is thus one launch per MoE GEMM,
not NUM_EXPERTS launches. For small/medium M where per-expert tiles = 1 or 2,
this removes the 256× dispatch overhead of variant A.

## When B beats A

- Q4_K at small M: A pays a fat oneDNN dispatch cost per expert; B runs one
  kernel for all of them. B wins up to ~M=8192.
- Q8_0 at small M: native int8 dequant in ESIMD is competitive with oneDNN.

## When B underperforms

- Q5_K / Q6_K at any M: scalar qh extract caps at ~4 TF.
- Very large M (≥ 16K): A's per-M-cached oneDNN primitive is more compute-
  optimal than B's fixed 16×8 DPAS tile at those shapes.
