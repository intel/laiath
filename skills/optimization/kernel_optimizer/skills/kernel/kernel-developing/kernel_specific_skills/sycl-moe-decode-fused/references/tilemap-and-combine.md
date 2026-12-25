# Tile-maps, shared-in-grid, dispatch by M, deterministic combine

Code lines refer to the files copied in [`../../sycl-persistent-decode-layer/assets/source/`](../../sycl-persistent-decode-layer/assets/source/README.md); `moe_shared_fused_decode_xe2.cpp` is identical to the public
[vllm-xpu-kernels copy](https://github.com/vllm-project/vllm-xpu-kernels/blob/fa29c975f7abda9b7c1affe27b7856559c687341/csrc/xpu/grouped_gemm/xe_2/moe_shared_fused_decode_xe2.cpp).

## 1. Pipeline (shared + routed, `moe_shared_fused_decode_xe2.cpp:8-16, 270-357`)

map → gather → gemm1 (gate/up) → act + shared-gate → gemm2 (down) → finalize. GEMMs reuse the sycl-tla
`MoE::xe_gemm` mainloop; each WG reads one tile-map entry `(expert, row_base, rows)`. Routed FP8 dequant
is done inside `xe_gemm` with per-expert FP32 scales.

## 2. Shared expert in the same grid (`:316-341`)

Grid = routed upper bound `umt * n_tiles` followed by `shared_m_tiles * n_tiles`; both share N/K/policy and
swap only A/B/D/scale pointers. WGs in `[total_mt[0] (device), upper bound)` return immediately.

## 3. Map construction (`:122-226`)

- Fast path (R ≤ 64, M ≤ tile_m, so ≤1 tile per expert): load ids to SLM once; each lane computes
  `perm_pos = less + before` and `tile(e) = count of distinct ids smaller than e`.
- Slow path: lane0 serial prefix using `>> tm_shift` instead of division; positions inside an expert by a
  work-group-scope local `atomic_ref::fetch_add`.
- Gemma variant (`gemma_moe_fused_decode_xe2.cpp:33-88`): group 0 builds the tile table with
  `exclusive_scan_over_group`; every other group owns one route and counts valid routes before it with
  `reduce_over_group` to get its destination row; x copied with 16 B `Vec8`. The map is fully rewritten each
  call — no memset needed. Deterministic and atomic-free.

## 4. Capacity and tails

- Tile-map capacity `umt = R` (not `min(R, E)`); for B1/B8 R ≤ E so memory is unchanged.
- Gather grid `R × ceil(K/4/64)·64` (2D, no integer division); return when `c >= K` or `dst < 0`. The old
  grid assumed H % 256 == 0 and missed/overran tails otherwise.
- Block-2D on dynamic row bases needs 64 B-aligned compact rows ⇒ H and I multiples of 32; width/pitch
  under 24 bits (`H ≤ MAX_BLOCK_2D_BYTES/2`, `I ≤ MAX_BLOCK_2D_BYTES/4`). Check before submit.

## 5. Dispatch by M (`gemma_moe_fused_decode_xe2.cpp:118-138, 354-368`)

`Grouped=false` for M ≤ 4: one WG row per route, gate GEMM reads `x[route/K]` directly. `Grouped=true` for
M 5..8: `prepare` builds the map and packs same-expert tokens into contiguous 8-row tiles.
tile_m: 8 rows when `M ≤ 64/top_k`, else 16 (tile8 never slower for H2048/I256/E256/top-k 8, M1..8).

## 6. Deterministic combine (`moe_shared_fused_decode_xe2.cpp:452-504`)

Each work-item owns 8 columns (16 B vectors); FP32 accumulate `w * partial[perm_pos]` in top-k slot order;
skip routes == −1; add `sigmoid(gate) * sh2`. MoE DOWN with 11 routes (10 routed + shared) in the INT4
path: WG of 12 SGs (11 + 1 idle) summing in SLM; round the routed sum to half before adding shared (unfused
order). Gemma: GELU-tanh in FP32, round to T, then `T(float(gelu) * up)`; invalid-expert tiles and
`row >= map[1]` act rows written as 0 (GSM8K 19/20 before and after, greedy 4/4 identical).

## 7. INT4 decode task layout (`csrc/qwen38/moe_sycl_block.h:100-200`, `fp8.cpp:304-360`)

Routed experts and the shared expert (incl. its gate column) flattened into one task space; FP8 variant
treats shared as route #11 in the same launch. MoE DOWN tile sweep (512-expert rotating cold set):
Tile8/16/32 = 25.62/23.49/28.09 µs.

## 8. Prefill without host sync (`csrc/qwen38/moe_sycl_prefill.cpp:28-165`)

One WG int64 `exclusive_scan_over_group` over 512 expert counts; static grid bound `ceil(m/8) + E − 1`;
tile → expert by binary search; invalid counts write NaN to outputs.
