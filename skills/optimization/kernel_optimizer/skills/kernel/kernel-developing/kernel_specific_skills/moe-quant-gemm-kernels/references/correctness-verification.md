# Correctness verification — shuffle, dequant, and int8-merge pipelines

This skill has three classes of "pre-oneDNN" weight transformation. Each one
has a specific correctness contract that must hold before calling oneDNN.
This doc explains the contracts, the per-format test patterns, and the tight
thresholds we use against the CPU reference.

## Three conversion pipelines

| Pipeline | Formats | Operation | Correctness contract |
|---|---|---|---|
| **Shuffle / repack** | Q4_0 (and int4 GS=128 natively) | Permutation of nibbles inside each group (Q4_0: 16 B/group with halved order → 16 B interleaved) | Bit-level identity: `dequant_after(packed_new) == dequant_before(packed_orig)` for every element. Pure permutation — zero arithmetic loss. |
| **Dequant to fp16** | Q4_K, Q5_K (both have `scale` and `min`) | Scatter-extract ql+qh bits, unsigned uval, `w = scale·uval − min` | Output weight value matches GGML `dequantize_row_q*_K` modulo fp16 rounding (L2-rel ≲ 10⁻³). |
| **Merge to signed int8** | Q6_K | Combine ql (4-bit) + qh (2-bit) into unsigned 0..63, subtract 32 for signed [-32, 31], store as s8. Scale applied by oneDNN via K-grouped weight-scale. | `w = scale · q_signed` matches GGML `dequantize_row_q6_K` (no min term — Q6_K is symmetric in GGML). |

Q8_0 and int4 GS=128 are **native** oneDNN types — no pre-transform.

## GGML Q6_K: why signed int8, not unsigned u8

Previous versions of this skill treated Q6_K like Q4_K/Q5_K, combining ql+qh
into 6-bit unsigned and storing as u8, with `min` as an external correction.
That was wrong. The GGML reference
(`ggml-quants.c :: dequantize_row_q6_K`) does:

```c
int q = (x[i].ql[k] & 0xF) | ((x[i].qh[k/2] >> 2*(k&3) & 0x3) << 4);
q -= 32;            // unsigned [0,63] → signed [-32, 31]
w[k] = d * sc[k/16] * q;    // no min term
```

So the correct mapping is:
- Unsigned uval = `ql_nib | (qh_2bit << 4)` ∈ [0, 63]
- Signed q      = `uval − 32`              ∈ [-32, 31]
- w             = `d · scale[g] · q`       (scale already absorbs `d`)

Storing as s8 makes the per-element value interpretable by oneDNN as signed
with a K-grouped fp16 scale — exactly what `fp16 × s8` matmul does. No
approximation, no engineering trade-off.

## Test patterns

### Pattern 1 — exact-value check per format

For each format, build a deterministic weight buffer with known bit patterns
and assert that `dequant(w)` matches a hand-computed value for a handful of
(row, k) pairs. Our shared `moe_common_gguf.h` provides `deq_weight(fmt, ql,
qh, qs, scale, min, row, k, R, K)` that mirrors the GGML reference element
by element. If the CPU reference disagrees with GGML for any element, fix
the reference first.

### Pattern 2 — MoE-pipeline L2-rel check

Each ULT's `check(r, M)` function:

1. Generates random weights + activations + logits with a fixed seed.
2. Runs the full MoE pipeline on GPU (topK → scatter → up_gate → silu*mul → down → gather).
3. Runs `cpu_moe_reference(hs, fmt, tok_idx, ref)` for one token (the same
   `tok_idx`) and computes `‖gpu − ref‖₂ / ‖ref‖₂`.
4. Pass if L2-rel < 0.15 (formats that use fp16 scratch and native-s8/u4).

### Pattern 3 — shuffle round-trip

For shuffle paths (Q4_0 repack):

```cpp
// Allocate a scratch buffer, convert original → repacked, then dequant both
// with their respective byte-layout rules and require element-wise equality
// within 1 ulp fp16.
convert_q40_repack(q, src, scratch, total_rows, K);
// Dequant side-by-side:
for (int i=0; i<total_rows*K; i++) {
    float a = deq_q40_original_layout(src, i, scale[i/GS]);
    float b = deq_q40_interleaved    (scratch, i, scale[i/GS]);
    assert_close(a, b, /*ulp=*/1);
}
```

## Current measured L2-rel (M=200, tok=3; 0.15 threshold)

| Format | Variant A | Variant B | Variant C (with hint) | Notes |
|------|------|------|------|------|
| int4_gs128 | 0.0006 | 0.0006 | 0.0006 | Native oneDNN u4 |
| q40_gs32   | 0.0005 | 0.0005 | 0.0005 | Shuffle → native oneDNN u4 |
| Q4_K       | 0.0003 | 0.0003 | 0.0003 | Dequant to fp16; oneDNN fp16×fp16 |
| Q5_K       | 0.0003 | 0.0002 | 0.0003 | Dequant to fp16; oneDNN fp16×fp16 |
| Q6_K       | **0.0006** | **0.0006** | **0.0006** | signed int8; oneDNN fp16×s8 (EXACT) |
| Q8_0       | 0.0006 | 0.0006 | 0.0006 | Native s8 + K-grouped scale |

All formats are below 0.001 — fp16 accumulation rounding, no algorithmic
error from the conversion pipeline.

Q6_K went from 0.0017 (with the prior drop-min approximation under 0.5
threshold) to 0.0006 under the standard 0.15 threshold — now it's exact.

## oneDNN config per format (cross-checked against correctness)

### int4_gs128 (native u4 + symmetric zp=8)

```cpp
auto wdt = memory::data_type::u4;
attr.set_scales(DNNL_ARG_WEIGHTS, (1<<1)|(1<<0), {128, 1}, f16);
attr.set_zero_points(DNNL_ARG_WEIGHTS, 0, {}, memory::data_type::u8);
// Caller sets zp_buf[0] = 8 (symmetric GPTQ)
```

### q40_gs32 (repack → native u4 + zp=8)

Same as int4_gs128 with `{32, 1}` groups. **Correctness depends on the repack
being a pure permutation** — verify by unpacking both layouts and comparing
element-wise.

### Q4_K / Q5_K (dequant-to-fp16 scratch → fp16×fp16)

```cpp
auto wdt = memory::data_type::f16;
// No scales attr — baked in.  No zero-points.
```

Correctness depends on the dequant kernel correctly reading `ql` (+ `qh`
pre-shuffled for Q5_K) and applying `scale * uval - min` per group.

### Q6_K (merge-to-s8 scratch → fp16×s8 with K-grouped scale)

```cpp
auto wdt = memory::data_type::s8;
attr.set_scales(DNNL_ARG_WEIGHTS, (1<<1)|(1<<0), {32, 1}, f16);
// No zero-points — Q6_K is symmetric (q∈[-32,31], mean 0).
```

Correctness depends on the merge kernel correctly extracting (ql|qh<<4),
subtracting 32, and writing int8. Common bug: forgetting the `-32` makes
every element biased by +32 × scale.

### Q8_0 (native s8 + K-grouped scale)

```cpp
auto wdt = memory::data_type::s8;
attr.set_scales(DNNL_ARG_WEIGHTS, (1<<1)|(1<<0), {32, 1}, f16);
// qs stored as uint8 on disk but reinterpreted as int8 by oneDNN.
```

No pre-transform. Correctness depends only on the fp16 scale matching the
GGML block scale.

## Debugging checklist when Q6_K correctness fails

1. **Did you subtract 32?** If `L2-rel` is ~0.3–0.5 and the output has a
   constant bias, the `-32` is missing.
2. **Did you use s8 (not u8) in oneDNN?** If `L2-rel > 1` and outputs are
   much larger than expected, oneDNN is treating the values as unsigned
   [0, 255] so the top bit appears as +128 instead of the negatives.
3. **Are you applying `min`?** Q6_K has no min term. If you subtract a
   per-group min after multiplying by scale, output is shifted by `-min` per
   group — L2-rel ~0.002–0.005 depending on the random min magnitude.
4. **Is the CPU reference correct?** Our `deq_weight(QFmt::Q6K, ...)` in
   `moe_common_gguf.h` is the canonical reference; match it.

## Debugging checklist when Q4_0 repack fails

1. **Layout interpretation**: Q4_0 stores `byte[k].lo = elem[k]` and
   `byte[k].hi = elem[k+16]` for k=0..15 per 32-element group. oneDNN u4
   interleaved stores `byte[j].lo = elem[2j]` and `byte[j].hi = elem[2j+1]`.
   For j = 0..7: out[j] packs elements 2j and 2j+1 (both from lo nibbles of
   bytes 2j and 2j+1). For j = 8..15: out[j] packs elements 2(j-8)+16 and
   2(j-8)+17 (both from hi nibbles of bytes 2(j-8) and 2(j-8)+1).
2. If only half the output is wrong, you likely conflated the two halves of
   the group.
3. If the repack "works" but oneDNN produces garbage, check that the scale
   layout is `[K/GS, N]` (oneDNN expects this for `set_scales` with mask=3
   and groups={GS, 1}).

## Debugging checklist when Q4_K/Q5_K dequant fails

1. Scale and min must be per-group-per-row (NOT per-row-only). If you
   forgot `/GROUP_SIZE`, per-group granularity collapses and L2-rel ~0.3.
2. Q5_K `qh` is **pre-shuffled** (`gemv-gguf-quant` skill layout). If you
   read it with the un-shuffled stride-8 pattern, bit-planes are wrong and
   L2-rel ~0.5+.
3. After dequant, the fp16 scratch should hold the real weight value. Spot
   check one element: `scratch[r * K + k]` ≈ `scale[r*nblk + k/GS] * ((ql|qh<<4)) - min[r*nblk + k/GS]` (within fp16 rounding).
