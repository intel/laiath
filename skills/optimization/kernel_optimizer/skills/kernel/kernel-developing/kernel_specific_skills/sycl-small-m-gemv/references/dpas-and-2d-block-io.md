# DPAS and 2D block I/O from SYCL for small-M projections

Code: `csrc/xpu/gemv/xe_2/fp8_gemv.hpp:17-200`, `csrc/qwen38/hc_down_fused_dpas.h:68-109`,
`hc_up_fused_dpas.h:181-205`, `sycl_block_io.h`, `fp8.cpp:668-744`, `hc_sycl.cpp:948-965` (all copied in [`../../sycl-persistent-decode-layer/assets/source/`](../../sycl-persistent-decode-layer/assets/source/README.md)).

## 1. Atoms and coordinates

- B (weights `[N,K]`, row-major, FP16 after decode or native FP16):
  `cute::detail::XeSubgroup2DBlockLoadTranspose<4, 8, 16, 1>`, coordinate `{kb/2, n}`, pitch `K*2` bytes.
- A (activations): `XeSubgroup2DBlockLoad<2, 16, MP, 1>`, coordinate `{kb, 0}`, height = real M → rows
  ≥ M are zero-filled by hardware.
- MMA: `gemv::Dpas<MP>` wraps `XE_{MP}x16x16_F32F16F16F32_TT`; MP ∈ {1, 2, 4, 8}.
- One SG produces 16 output rows; M padded to MP is the DPAS repeat count, so weight cost per byte is
  ~independent of M.
- Preconditions: 2D base address 64 B aligned (some M2 vector paths only 4 B), block width/pitch within
  the 24-bit limit (`H ≤ MAX_BLOCK_2D_BYTES/2` etc.) — check before submit, return fallback otherwise.

## 2. 1D block loads in SYCL

`group_load` with `data_placement_striped + contiguous_memory + full_group + alignment<4>` on a
decorated global pointer. Load as `vec<uint32_t, N/2>` and `bit_cast` to half — requesting `vec<half>`
directly returned wrong values on B70 + oneAPI 2025.3. The unaligned fallback reproduces the same striped
lane layout with scalar loads so both paths are bit-identical.

## 3. Dispatch on M

`run.template operator()<1|2|4|8>()`; K-split varies with M and shape, e.g. FP8 MoE UP: M1 → KS 20 (I80)
/ 8 (I160); I80 & M≥5 → 4; I160 & M=5 → 16. HC DOWN: M1 `Rows1/Splits8`, M>1 `Rows2/Splits4`.
FP8 GEMV generic: N≤512 → KS16; M≥5 & N≥4096 → KS2 + RG4 (packed epilogue, 128 B stores, ~2%);
else KS4/RG1. Two weights in one launch: small one first; if the small part fills only half a WG,
double its K-split.

## 4. K-split epilogue

Each SG strides K by `KS*16`; partials to SLM `partial[(s*MP + row)*SG + lane]`; then rows are
distributed over splits (`for row = split; row < m; row += KS`) and each row sums s = 0..KS−1 in fixed
order (deterministic, parallel epilogue). No global scratch.

## 5. Measured

- TP2 FP8 dense (cold weights, graph): gate_up 134.0→127.2 µs, down 73.2→65.7 µs, qkv 71.0→65.6 µs with
  KS 31/62/20 → 92–95% of 608 GB/s effective.
- Qwen4 TP2 trunk FP8 projections ~491–546 GB/s.
- A standalone FP8 GEMV historically gave only −0.18 ms E2E (graph on) — check the E2E budget first.
