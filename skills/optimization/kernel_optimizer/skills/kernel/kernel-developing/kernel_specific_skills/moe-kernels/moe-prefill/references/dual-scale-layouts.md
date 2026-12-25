# Dual Scale Layouts: GGEMV vs oneDNN Requirements

## The Conflict

GGEMV and oneDNN need different scale tensor layouts for the same GPTQ quantization:

| Path | Scale shape | Access pattern | Why |
|------|------------|----------------|-----|
| GGEMV | `[E, 2*N, K/GS]` | Strided gather: N positions at same K/GS index | DPAS tiles iterate over K, need all N scales per K-block |
| oneDNN | `[E, K/GS, 2*N]` | Contiguous per K-group | `set_scales(mask=3, groups={GS,1})` expects K/GS as leading dim |

GGEMV needs N-contiguous-then-K (non-transposed) because each work-item handles N=32
output columns and iterates over K in blocks of BS=128. At each K-block, it gathers 32
scales from different N positions at the same K/GS offset.

oneDNN needs K-contiguous-then-N (transposed) because its internal tiling iterates
K-major and expects `scale[k_group][n]` layout for efficient vectorized access.

## Resolution: Lazy Transposition

```python
def _ensure_transposed_scales(self):
    """One-time lazy creation of transposed scales for oneDNN path."""
    if self._scales_transposed:
        return
    # w13_scales: [E, 2*N, K/GS] → [E, K/GS, 2*N]
    self.w13_scales_t = self.w13_scales.permute(0, 2, 1).contiguous()
    # w2_scales: [E, K, N/GS] → [E, N/GS, K]
    self.w2_scales_t = self.w2_scales.permute(0, 2, 1).contiguous()
    # Same for zero points
    self.w13_zp_t = self.w13_zp.permute(0, 2, 1).contiguous()
    self.w2_zp_t = self.w2_zp.permute(0, 2, 1).contiguous()
    self._scales_transposed = True
```

Called once on first prefill forward. Decode-only workloads never pay the transpose cost.

## Memory Impact

For MiniCPM5 (E=160, N=512, K=2048, GS=128):
- w13_scales: `[160, 1024, 16]` × 2 bytes = 5.0 MB (non-transposed)
- w13_scales_t: `[160, 16, 1024]` × 2 bytes = 5.0 MB (transposed, identical size)
- Total overhead: ~10 MB extra for transposed copies (negligible vs ~2.5 GB model)

## Decode Scale Access (Non-transposed)

Decode GEMV uses `block_load` on the K/GS dimension (contiguous innermost):
```cpp
// scale_ptr points to weight[expert][row][0]
// K/GS = 16 for GS=128, K=2048 — fits in one block_load
simd<fp16, 16> scales = block_load<fp16, 16>(scale_ptr);
```

If forced to use transposed layout (env var `MINICPM5_ESIMD_MOE_TS=1`), decode falls
back to strided scalar loads — measurably slower due to non-contiguous access.

## Transposed-Scale Decode Variant (`_ts` Suffix)

For debugging or when only one scale layout is available:
```cpp
// Strided access: stride = 2*N in K/GS dimension
float s = scale_ptr[ki * scale_stride];  // ki = k-block index
```

This is ~10-15% slower than contiguous block_load and exists only as a compatibility path.
