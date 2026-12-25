// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Host-side MoE prefill group-GEMM helpers: token gather + weighted scatter-add.
//
// Used by moe_forward (prefill) to batch per-expert work:
//   1. gather_rows_f32  : gathered[m_e, hidden] = normed[token_of[m_e], hidden]
//   2. DPAS GEMM gate/up at M=m_e against the single expert's Q4_0 slice
//   3. SwiGLU on m_e * intermediate elements
//   4. DPAS GEMM down at M=m_e
//   5. scatter_add_rows_weighted_f32 : moe_accum[token_of[m_e], :] += w[m_e] * down[m_e, :]
//
// Both helpers are plain SYCL (not ESIMD); the hot path is DRAM-bandwidth-bound.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include "ffi.h"

using bf16 = sycl::ext::oneapi::bfloat16;

extern sycl::queue& get_queue();


// bf16 gather: src f32 → dst bf16, rows indexed by indices[M].
// Used before LGRF GGEMV which consumes bf16 input.
//
// Fast path (kernel_optimizer run mc5-prefill-gather-t134, MiniCPM5 prefill
// M=65536 ncols=2048: 5.76 -> 3.29 ms, bit-identical): each ESIMD work-item
// gathers ROWS_PT consecutive output rows over a 128-column slab (block loads
// of f32, exact RTE f32->bf16 in integer arithmetic, block stores of bf16).
// Used when ncols % 64 == 0, src/dst are 4-byte aligned and M*ncols fits in
// int32; everything else (incl. 2-byte aligned dst) takes the original
// per-element kernel.
namespace laiath_gather_f32_bf16 {
using namespace sycl::ext::intel::esimd;

constexpr int COLS_PT = 128;  // columns per work-item (= slab width)
constexpr int ROWS_PT = 8;    // consecutive sorted rows per work-item
constexpr int WG_ROWS = 16;   // row groups per workgroup

// exact RTE f32 -> bf16; NaN -> quiet NaN keeping sign
template <int N>
static inline simd<uint16_t, N> to_bf16_bits(simd<float, N> v) {
    simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    simd<uint32_t, N> nanv = (u >> 16) | 0x40u;
    simd_mask<N> isnan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    r = merge(nanv, r, isnan);
    return convert<uint16_t>(r);
}

template <int N, int DALN>
static inline void piece(const float* s, uint16_t* d) {
    simd<float, N> v = block_load<float, N>(s, properties{alignment<4>});
    block_store<uint16_t, N>(d, to_bf16_bits<N>(v), properties{alignment<DALN>});
}

template <int DALN>
static void launch_fast(sycl::queue& q, const float* src, const int* indices,
                        uint16_t* dst, int M, int ncols) {
    const int nslab = (ncols + COLS_PT - 1) / COLS_PT;
    const size_t rg = ((size_t)M + ROWS_PT - 1) / ROWS_PT;
    const size_t gm = (rg + WG_ROWS - 1) / WG_ROWS * WG_ROWS;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<3>(sycl::range<3>((size_t)nslab, gm, 1),
                              sycl::range<3>(1, WG_ROWS, 1)),
            [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                const int row0 = (int)it.get_global_id(1) * ROWS_PT;
                if (row0 >= M) return;
                const size_t col = (size_t)it.get_global_id(0) * COLS_PT;
                if (col >= (size_t)ncols) return;
                if (col + COLS_PT <= (size_t)ncols && row0 + ROWS_PT <= M) {
                    simd<int, ROWS_PT> idx =
                        block_load<int, ROWS_PT>(indices + row0, properties{alignment<4>});
#pragma unroll
                    for (int r = 0; r < ROWS_PT; ++r) {
                        const float* s = src + (size_t)idx[r] * ncols + col;
                        uint16_t* d = dst + (size_t)(row0 + r) * ncols + col;
                        piece<COLS_PT, DALN>(s, d);
                    }
                } else {
                    // tail rows / tail slab (ncols % 128 == 64): guarded, 64-wide pieces
                    const int cw = (int)(((size_t)ncols - col) < (size_t)COLS_PT
                                             ? ((size_t)ncols - col) : (size_t)COLS_PT);
                    for (int r = 0; r < ROWS_PT; ++r) {
                        const int row = row0 + r;
                        if (row < M) {
                            const float* s = src + (size_t)indices[row] * ncols + col;
                            uint16_t* d = dst + (size_t)row * ncols + col;
                            for (int pos = 0; pos < cw; pos += 64)
                                piece<64, DALN>(s + pos, d + pos);
                        }
                    }
                }
            });
    });
}
}  // namespace laiath_gather_f32_bf16

extern "C" LAIATH_API
int laiath_gather_rows_f32_to_bf16(
    const float* src, const int* indices, uint16_t* dst,
    int M, int ncols)
{
    try {
        auto& q = get_queue();
        if (M > 0 && ncols > 0 && (ncols % 64) == 0 &&
            (((uintptr_t)src | (uintptr_t)dst) & 3) == 0 &&
            ((long long)M * ncols) < 2147483647LL) {
            if (((uintptr_t)dst & 15) == 0)
                laiath_gather_f32_bf16::launch_fast<16>(q, src, indices, dst, M, ncols);
            else
                laiath_gather_f32_bf16::launch_fast<4>(q, src, indices, dst, M, ncols);
            return 0;
        }
        constexpr int BLOCK = 256;
        const int total = M * ncols;
        const int grid  = (total + BLOCK - 1) / BLOCK * BLOCK;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(grid, BLOCK),
                [=](sycl::nd_item<1> item) {
                    const int tid = (int)item.get_global_id(0);
                    if (tid >= total) return;
                    const int t = tid / ncols;
                    const int c = tid - t * ncols;
                    const int src_row = indices[t];
                    float v = src[(size_t)src_row * ncols + c];
                    dst[tid] = sycl::bit_cast<uint16_t>(static_cast<bf16>(v));
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] gather_rows_f32_to_bf16 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] gather_rows_f32_to_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gather_rows_f32_to_bf16 unknown foreign exception\n");
        return -3;
    }
}

// bf16 -> bf16 row gather: dst[m, ncols] = src[indices[m], ncols], where
// `indices` is DEVICE-resident (never touched by the host). Sibling of the
// f32->bf16 gather above, but a RAW uint16 copy — no float round-trip — so
// the gathered row is BIT-IDENTICAL to the source row.
//
// Added for DSpark's sequential markov chain (`dspark.rs::dspark_generate`):
// step k's markov bias is `w2 @ w1[prev_id]` where `prev_id` is step (k-1)'s
// ON-DEVICE argmax. Doing the `w1` row select here, from a device-resident
// index, removes the per-step 4-byte D2H that previously had to complete
// before the next step's matvec could be launched. Runs on the SAME in-order
// main queue as the argmax and the ESIMD matvec (all use `get_queue()`), so
// argmax(k-1) -> gather(k) -> matvec(k) ordering needs no host sync.
extern "C" LAIATH_API
int laiath_gather_rows_bf16(
    const uint16_t* src, const int* indices, uint16_t* dst,
    int M, int ncols)
{
    try {
        auto& q = get_queue();
        constexpr int BLOCK = 256;
        const int total = M * ncols;
        if (total <= 0) return 0;
        const int grid  = (total + BLOCK - 1) / BLOCK * BLOCK;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(grid, BLOCK),
                [=](sycl::nd_item<1> item) {
                    const int tid = (int)item.get_global_id(0);
                    if (tid >= total) return;
                    const int t = tid / ncols;
                    const int c = tid - t * ncols;
                    const int src_row = indices[t];
                    dst[tid] = src[(size_t)src_row * ncols + c];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] gather_rows_bf16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] gather_rows_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] gather_rows_bf16 unknown foreign exception\n");
        return -3;
    }
}

// bf16 -> bf16 indexed row SCATTER: dst[indices[m], ncols] = src[m, ncols]
// for m < M. The inverse of `laiath_gather_rows_bf16` above: a RAW uint16 copy
// (no arithmetic, no float round-trip), so every written dst row is
// BIT-IDENTICAL to its src row. `indices` is DEVICE-resident.
//
// Added for DSpark radix prefix reuse (KD-DR1, plan-radix-dspark.md §5): it
// publishes the head-major DFlashCtxCache rows of one (layer, head) into the
// paged draft pool under radix block ids (pool row = (b*page + r)*n_kv + h).
// Considered and rejected: (a) an optional dst-index argument on
// `laiath_gather_rows_bf16` (null sentinel) - that entry is on hot MoE paths,
// so its signature/specialisation would change for every caller; (b) per-row
// memcpy_d2d (~655k launches at 32k); (c) per-block strided 2-D copy (no 2-D
// memcpy entry in gpu.rs).
//
// Bounds: rows with indices[m] < 0 or >= dst_rows are SKIPPED (nothing is
// written), so a bad index can never write outside dst[0, dst_rows*ncols).
// Callers that need to detect bad indices validate them on the host (the
// index list is host-built). Precondition: indices are pairwise distinct;
// with duplicates, which src row lands in the shared dst row is unspecified.
// Rows of dst not named by any index are left untouched.
//
// Vector path when ncols % 8 == 0 and src/dst are 16-byte aligned: each
// work-item copies 16 B (8 bf16). Otherwise one work-item per element.
// Return: 0 ok (M == 0 is a no-op), -4 bad argument, -1/-2/-3 exceptions.
extern "C" LAIATH_API
int laiath_scatter_rows_bf16(
    const uint16_t* src, const int* indices, uint16_t* dst,
    int M, int ncols, int dst_rows)
{
    try {
        if (M == 0) return 0;
        if (M < 0 || ncols <= 0 || dst_rows < 0 ||
            src == nullptr || indices == nullptr || dst == nullptr) {
            std::fprintf(stderr,
                "[LAIATH] scatter_rows_bf16 bad args M=%d ncols=%d dst_rows=%d\n",
                M, ncols, dst_rows);
            return -4;
        }
        auto& q = get_queue();
        constexpr size_t BLOCK = 256;
        const bool vec_ok = (ncols % 8) == 0 &&
            (((uintptr_t)src | (uintptr_t)dst) & 15) == 0;
        if (vec_ok) {
            const size_t vpr   = (size_t)ncols / 8;          // 16-B vectors per row
            const size_t total = (size_t)M * vpr;
            const size_t grid  = (total + BLOCK - 1) / BLOCK * BLOCK;
            const sycl::uint4* s4 = reinterpret_cast<const sycl::uint4*>(src);
            sycl::uint4* d4 = reinterpret_cast<sycl::uint4*>(dst);
            q.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>(grid, BLOCK),
                    [=](sycl::nd_item<1> item) {
                        const size_t tid = item.get_global_id(0);
                        if (tid >= total) return;
                        const size_t m = tid / vpr;
                        const size_t v = tid - m * vpr;
                        const int dr = indices[m];
                        if (dr < 0 || dr >= dst_rows) return;
                        d4[(size_t)dr * vpr + v] = s4[tid];
                    });
            });
        } else {
            const size_t nc    = (size_t)ncols;
            const size_t total = (size_t)M * nc;
            const size_t grid  = (total + BLOCK - 1) / BLOCK * BLOCK;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>(grid, BLOCK),
                    [=](sycl::nd_item<1> item) {
                        const size_t tid = item.get_global_id(0);
                        if (tid >= total) return;
                        const size_t m = tid / nc;
                        const size_t c = tid - m * nc;
                        const int dr = indices[m];
                        if (dr < 0 || dr >= dst_rows) return;
                        dst[(size_t)dr * nc + c] = src[tid];
                    });
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] scatter_rows_bf16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] scatter_rows_bf16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] scatter_rows_bf16 unknown foreign exception\n");
        return -3;
    }
}

// bf16 scatter-add: src bf16, dst f32 (converts bf16→f32 and adds).
// IMPORTANT: When the MoE group-GEMM runs ALL chunks in one scatter pass,
// each destination token is hit `n_used` times (once per routed expert), so
// two threads can race on the same `dst[dst_row, c]`. Use sycl atomic_ref.
extern "C" LAIATH_API
int laiath_scatter_add_rows_weighted_bf16_to_f32(
    const uint16_t* src, const int* target_idx, const float* weight,
    float* dst, int M, int ncols)
{
    try {
        auto& q = get_queue();
        constexpr int BLOCK = 256;
        const int total = M * ncols;
        const int grid  = (total + BLOCK - 1) / BLOCK * BLOCK;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(grid, BLOCK),
                [=](sycl::nd_item<1> item) {
                    const int tid = (int)item.get_global_id(0);
                    if (tid >= total) return;
                    const int t = tid / ncols;
                    const int c = tid - t * ncols;
                    const int dst_row = target_idx[t];
                    const float w = weight[t];
                    float v = static_cast<float>(sycl::bit_cast<bf16>(src[tid]));
                    float* dst_elem = &dst[(size_t)dst_row * ncols + c];
                    sycl::atomic_ref<float,
                        sycl::memory_order::relaxed,
                        sycl::memory_scope::device,
                        sycl::access::address_space::global_space> a(*dst_elem);
                    a.fetch_add(w * v);
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] scatter_add_rows_weighted_bf16_to_f32 error: %s\n",
            e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] scatter_add_rows_weighted_bf16_to_f32 error: %s\n",
            e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] scatter_add_rows_weighted_bf16_to_f32 unknown foreign exception\n");
        return -3;
    }
}

// Atomicless grouped scatter-add (Round 51B / Round 77 re-validation).
//
// Replaces the global `atomic_ref<float>::fetch_add` of the per-element scatter
// with a plain non-atomic store: each (t, c) thread reads the n_used
// contributions for destination row `t` from the inverse permutation, sums
// them, and writes ONE store. No race because each (t, c) destination slot
// is owned by exactly one thread.
//
// Inputs:
//   src        : bf16 [M_src=seq_len * n_used, ncols] — packed-by-expert
//                source rows (gather output of the MoE down projection).
//   inv_perm   : i32  [seq_len, n_used] — inv_perm[t, k] = i, where i is the
//                position in src/inv_weight that contains token t's k-th
//                contribution. Built host-side alongside flat_tokidx.
//   inv_weight : f32  [seq_len, n_used] — pre-permuted router weights so
//                inv_weight[t, k] == flat_weight[inv_perm[t, k]].
//   dst        : f32  [seq_len, ncols]   — destination accumulator.
//                Caller MUST zero before launch (kernel uses '=' not '+=').
//   seq_len    : number of destination rows.
//   ncols      : columns per row (e.g., hidden=2048).
//   n_used     : number of contributions per destination row (e.g., topk=8).
//
// Layout of work: 1D grid over seq_len * ncols, BLOCK=256.
extern "C" LAIATH_API
int laiath_scatter_add_rows_weighted_bf16_to_f32_grouped(
    const uint16_t* src, const int* inv_perm, const float* inv_weight,
    float* dst, int seq_len, int ncols, int n_used)
{
    try {
        auto& q = get_queue();
        constexpr int BLOCK = 256;
        const int total = seq_len * ncols;
        const int grid  = (total + BLOCK - 1) / BLOCK * BLOCK;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(grid, BLOCK),
                [=](sycl::nd_item<1> item) {
                    const int tid = (int)item.get_global_id(0);
                    if (tid >= total) return;
                    const int t = tid / ncols;
                    const int c = tid - t * ncols;
                    const int* perm_row = inv_perm + (size_t)t * n_used;
                    const float* w_row  = inv_weight + (size_t)t * n_used;
                    float acc = 0.f;
                    for (int k = 0; k < n_used; ++k) {
                        const int i = perm_row[k];
                        const float w = w_row[k];
                        const float v = static_cast<float>(
                            sycl::bit_cast<bf16>(src[(size_t)i * ncols + c]));
                        acc = sycl::fma(w, v, acc);
                    }
                    dst[(size_t)t * ncols + c] = acc;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] scatter_add_rows_weighted_bf16_to_f32_grouped error: %s\n",
            e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr,
            "[LAIATH] scatter_add_rows_weighted_bf16_to_f32_grouped error: %s\n",
            e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] scatter_add_rows_weighted_bf16_to_f32_grouped unknown foreign exception\n");
        return -3;
    }
}


// =============================================================================
// Device-side dequant-gather: read ONE row from a Q4_0 or Q8_0 [vocab, hidden]
// weight table, indexed by a DEVICE-RESIDENT int32 token_id, and write a
// dequantized f32 row to dst. Eliminates the host round-trip that the MTP
// draft loop's `argmax_out.copy_to_host(...)` + host-side embed_lookup
// inflicted (~3 ms wait × 3 draft steps per round = ~9 ms/round).
//
// Layout:
//   Q4_0 row = [vocab, blocks_per_row * 18 bytes]  where block=32, 18B=(2B d + 16B packed nibbles).
//   Q8_0 row = [vocab, blocks_per_row * 34 bytes]  where block=32, 34B=(2B d + 32B int8).
//
// Inputs:
//   weight_base: raw u8 pointer to the Q4_0/Q8_0 table.
//   token_idx_device: int32 device-resident token id (caller passes
//                     `buf.argmax_out` from the MTP draft argmax).
//   dst: f32 [hidden_size] output row.
//
// Dispatch: one WG of 256 threads; grid-stride over `hidden_size`.
// =============================================================================

extern "C" LAIATH_API
int laiath_dequant_gather_row_q4_0(
    const void* weight_base,
    const int*  token_idx_device,
    float*      dst,
    int hidden_size)
{
    try {
        auto& q = get_queue();
        constexpr int BLOCK_ELEMS = 32;
        constexpr int BLOCK_BYTES = 18;  // Q4_0: 2B fp16 scale + 16B packed nibbles
        const int blocks_per_row = hidden_size / BLOCK_ELEMS;
        const size_t bytes_per_row = (size_t)blocks_per_row * BLOCK_BYTES;
        const uint8_t* weight = reinterpret_cast<const uint8_t*>(weight_base);

        // One WG, BLOCK threads, grid-strided over blocks_per_row.
        constexpr int WG = 256;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(WG, WG),
                [=](sycl::nd_item<1> item) {
                    const int tid = item.get_local_id(0);
                    const int row = token_idx_device[0];
                    const uint8_t* row_bytes = weight + (size_t)row * bytes_per_row;
                    // Each thread handles one or more 32-element blocks.
                    for (int b = tid; b < blocks_per_row; b += WG) {
                        const uint8_t* blk = row_bytes + (size_t)b * BLOCK_BYTES;
                        // Scale = fp16 stored at blk[0..2] little-endian.
                        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                        const float d = (float)sycl::bit_cast<sycl::half>(d_bits);
                        // 16 packed bytes, each byte has 2 nibbles
                        // (first nibble: weight[i], second nibble: weight[i+16]).
                        const int dst_off = b * BLOCK_ELEMS;
                        #pragma unroll
                        for (int i = 0; i < 16; i++) {
                            const uint8_t p = blk[2 + i];
                            const int lo = (int)(p & 0x0F) - 8;
                            const int hi = (int)((p >> 4) & 0x0F) - 8;
                            dst[dst_off + i]      = d * (float)lo;
                            dst[dst_off + i + 16] = d * (float)hi;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q4_0 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q4_0 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q4_0 unknown foreign exception\n");
        return -3;
    }
}

// Phase-2 step 2.5 (task 04-28-q4km-fast-decode-mtp): Q4_K gather-row for MTP.
// Required by `phase1-gguf-facts.md` — Qwen3.6 Q4_K_M's `token_embd.weight` is
// Q4_K (NOT Q8_0 as the original PRD claimed). Without this kernel,
// `mtp_int4.rs:780` device-gather error-exits on dtype 12. Mirrors the q4_0
// template above; dequant per K-080 (deleted, no replacement -- see issue #1177) §3:
//   block layout: 144B = [d:fp16(2), dmin:fp16(2), scales:u8[12], qs:u8[128]]
//   8 sub-blocks per super-block; sub-block j has 32 weights: 16 even + 16 odd.
//   sc[j], mn[j] are 6-bit each, packed across the 12 scales bytes via
//   `decode_q4k_scales` pattern (see esimd_moe_batched.cpp:29-39 reference).
//   weight[l_even] = d * sc[is] * (qs[l] & 0x0F) - dmin * mn[is]
//   weight[l_odd]  = d * sc[is] * ((qs[l] >> 4) & 0x0F) - dmin * mn[is]   (l in [0..32), is = 2*chunk + l/16)
extern "C" LAIATH_API
int laiath_dequant_gather_row_q4_k(
    const void* weight_base,
    const int*  token_idx_device,
    float*      dst,
    int hidden_size)
{
    try {
        auto& q = get_queue();
        constexpr int QK_K = 256;
        constexpr int BLOCK_BYTES = 144;
        const int blocks_per_row = hidden_size / QK_K;
        const size_t bytes_per_row = (size_t)blocks_per_row * BLOCK_BYTES;
        const uint8_t* weight = reinterpret_cast<const uint8_t*>(weight_base);

        constexpr int WG = 256;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(WG, WG),
                [=](sycl::nd_item<1> item) {
                    const int tid = item.get_local_id(0);
                    const int row = token_idx_device[0];
                    const uint8_t* row_bytes = weight + (size_t)row * bytes_per_row;
                    // Each thread handles one or more super-blocks (256 elems each).
                    for (int b = tid; b < blocks_per_row; b += WG) {
                        const uint8_t* blk = row_bytes + (size_t)b * BLOCK_BYTES;
                        // d, dmin (fp16, little-endian)
                        uint16_t d_bits  = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                        uint16_t dm_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
                        const float d    = (float)sycl::bit_cast<sycl::half>(d_bits);
                        const float dmin = (float)sycl::bit_cast<sycl::half>(dm_bits);
                        const uint8_t* sc_pack = blk + 4;    // 12 bytes
                        const uint8_t* qs      = blk + 16;   // 128 bytes
                        // Decode 8 (sc, mn) pairs per super-block. Per K-080 (deleted, no replacement -- see issue #1177) §3 lines
                        // 146-164 + esimd_moe_batched.cpp:29-39 canonical decoder.
                        // Layout for j in [0..8):
                        //   j < 4: sc[j] = sc_pack[j] & 0x3F   ; mn[j] = sc_pack[j+4] & 0x3F
                        //   j >= 4: sc[j] = (sc_pack[j+4] & 0x0F) | ((sc_pack[j-4] >> 6) << 4)
                        //           mn[j] = (sc_pack[j+4]  >> 4)  | ((sc_pack[j  ] >> 6) << 4)
                        float sc[8], mn[8];
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            sc[j]   = (float)(sc_pack[j]     & 0x3F);
                            mn[j]   = (float)(sc_pack[j + 4] & 0x3F);
                            sc[j+4] = (float)((sc_pack[j + 8] & 0x0F) | ((sc_pack[j    ] >> 6) << 4));
                            mn[j+4] = (float)((sc_pack[j + 8] >>   4) | ((sc_pack[j + 4] >> 6) << 4));
                        }
                        // Now decode 256 weights = 8 sub-blocks × 32 weights.
                        // Each sub-block uses 16 packed bytes from qs.
                        // Pattern matches K-080 (deleted, no replacement -- see issue #1177) §3 lines 169-174:
                        //   chunk c in [0..4): processes 64 weights at qs offset c*32, sub-blocks 2c (even) + 2c+1 (odd)
                        //   sub-block 2c   (32 even-low-nibble weights): l in [0..32)
                        //   sub-block 2c+1 (32 odd-high-nibble weights): l in [0..32)
                        const int dst_off = b * QK_K;
                        #pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const int qs_off = c * 32;  // offset into packed qs array
                            const int el_off = c * 64;  // offset into output elements (64 per chunk)
                            const int is_even = 2 * c;
                            const int is_odd  = 2 * c + 1;
                            const float d_sc_even   = d * sc[is_even];
                            const float dm_mn_even  = dmin * mn[is_even];
                            const float d_sc_odd    = d * sc[is_odd];
                            const float dm_mn_odd   = dmin * mn[is_odd];
                            #pragma unroll
                            for (int l = 0; l < 32; l++) {
                                const uint8_t p = qs[qs_off + l];
                                const float w_lo = d_sc_even * (float)(p & 0x0F)        - dm_mn_even;
                                const float w_hi = d_sc_odd  * (float)((p >> 4) & 0x0F) - dm_mn_odd;
                                dst[dst_off + el_off + l]       = w_lo;
                                dst[dst_off + el_off + l + 32]  = w_hi;
                            }
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q4_k error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q4_k error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q4_k unknown foreign exception\n");
        return -3;
    }
}

// Task 12-11 (Qwen4-35B-A3B DFlash2) plan.md sec. 9 K5: Q5_K gather-row for
// the DFlash2 mask-token embedding (target token_embd is Q5_K [2048, 248320]).
// Same signature as laiath_dequant_gather_row_q4_k. Bit-exact vs the host
// oracle `dequantize_q5_k` (laiath-model reference/dequant.rs) cast to f32:
// d*sc, dmin*mn and (d*sc)*q (<= 22 significant bits) are exact in f32, so the
// single rounding of the final subtraction equals the f64 -> f32 cast.
//   block layout: 176B = [d:fp16(2), dmin:fp16(2), scales:u8[12], qh:u8[32], qs:u8[128]]
//   element w of a super-block: chunk = w/64, half = (w%64)/32, l = w%32,
//   is = 2*chunk + half, q = (half ? qs[chunk*32+l] >> 4 : qs[chunk*32+l] & 0xF)
//        + 16 * ((qh[l] >> is) & 1)
//   out = d*sc[is] * q - dmin*mn[is]   (sc/mn decoded as for Q4_K)
// One work-item per output element (hidden_size items, WG 256 = one
// super-block per work-group): fully parallel, no SLM, no barriers.
// Returns 1 (nothing submitted) when hidden_size is not a positive multiple of
// 256 or a pointer is null.
extern "C" LAIATH_API
int laiath_dequant_gather_row_q5_k(
    const void* weight_base,
    const int*  token_idx_device,
    float*      dst,
    int hidden_size)
{
    if (weight_base == nullptr || token_idx_device == nullptr || dst == nullptr) return 1;
    if (hidden_size <= 0 || hidden_size % 256 != 0) return 1;
    try {
        auto& q = get_queue();
        constexpr int QK_K = 256;
        constexpr int BLOCK_BYTES = 176;
        const int blocks_per_row = hidden_size / QK_K;
        const size_t bytes_per_row = (size_t)blocks_per_row * BLOCK_BYTES;
        const uint8_t* weight = reinterpret_cast<const uint8_t*>(weight_base);

        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>((size_t)hidden_size, (size_t)QK_K),
                [=](sycl::nd_item<1> item) {
                    const int i = (int)item.get_global_id(0);
                    const int b = i / QK_K;
                    const int w = i % QK_K;
                    const int chunk = w >> 6;
                    const int half  = (w >> 5) & 1;
                    const int l     = w & 31;
                    const int is    = 2 * chunk + half;
                    const int row = token_idx_device[0];
                    const uint8_t* blk = weight + (size_t)row * bytes_per_row + (size_t)b * BLOCK_BYTES;
                    const uint16_t d_bits  = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    const uint16_t dm_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
                    const float d    = (float)sycl::bit_cast<sycl::half>(d_bits);
                    const float dmin = (float)sycl::bit_cast<sycl::half>(dm_bits);
                    const uint8_t* sp = blk + 4;     // 12 scale bytes
                    const uint8_t* qh = blk + 16;    // 32 bytes
                    const uint8_t* qs = blk + 48;    // 128 bytes
                    int sc, mn;
                    if (is < 4) {
                        sc = sp[is] & 0x3F;
                        mn = sp[is + 4] & 0x3F;
                    } else {
                        sc = (sp[is + 4] & 0x0F) | ((sp[is - 4] >> 6) << 4);
                        mn = (sp[is + 4] >>   4) | ((sp[is    ] >> 6) << 4);
                    }
                    const uint8_t p = qs[chunk * 32 + l];
                    const int lo4 = half ? (p >> 4) : (p & 0x0F);
                    const int qv  = lo4 + (((qh[l] >> is) & 1) << 4);
                    const float d_sc  = d * (float)sc;
                    const float dm_mn = dmin * (float)mn;
                    dst[i] = d_sc * (float)qv - dm_mn;
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q5_k error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q5_k error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q5_k unknown foreign exception\n");
        return -3;
    }
}

extern "C" LAIATH_API
int laiath_dequant_gather_row_q8_0(
    const void* weight_base,
    const int*  token_idx_device,
    float*      dst,
    int hidden_size)
{
    try {
        auto& q = get_queue();
        constexpr int BLOCK_ELEMS = 32;
        constexpr int BLOCK_BYTES = 34;  // Q8_0: 2B fp16 scale + 32B int8 weights
        const int blocks_per_row = hidden_size / BLOCK_ELEMS;
        const size_t bytes_per_row = (size_t)blocks_per_row * BLOCK_BYTES;
        const uint8_t* weight = reinterpret_cast<const uint8_t*>(weight_base);

        constexpr int WG = 256;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(WG, WG),
                [=](sycl::nd_item<1> item) {
                    const int tid = item.get_local_id(0);
                    const int row = token_idx_device[0];
                    const uint8_t* row_bytes = weight + (size_t)row * bytes_per_row;
                    for (int b = tid; b < blocks_per_row; b += WG) {
                        const uint8_t* blk = row_bytes + (size_t)b * BLOCK_BYTES;
                        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                        const float d = (float)sycl::bit_cast<sycl::half>(d_bits);
                        const int dst_off = b * BLOCK_ELEMS;
                        #pragma unroll
                        for (int i = 0; i < BLOCK_ELEMS; i++) {
                            const int8_t q = (int8_t)blk[2 + i];
                            dst[dst_off + i] = d * (float)q;
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q8_0 error: %s\n", e.what());
        return -1;

    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q8_0 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_row_q8_0 unknown foreign exception\n");
        return -3;
    }
}

// =============================================================================
// KG1 (task 12-11-qwen38-flash-iq2-mtp, plan.md 34.4 C-GATHER / 34.5): device
// IQ4_XS row gather for the qwen4exp token_embd [vocab, hidden] table.
//
//   dst[r * hidden + c] = dequant(row ids_device[r])[c]   for r < n_rows
//
// A new entry (not an arm of the single-row family above): that family takes
// one row and no row count, and the qwen4exp sites gather up to a prefill
// pass of rows (n = 1..16384) into the caller's contiguous [n, hidden]
// block_out. Same file / launch style (plain SYCL, DRAM-bound) as the family.
//
// Exactness (bitwise equal to laiath_model::dequant_ref::dequant_row(23)):
//   * the f16 super-block scale `d` is decoded in integer arithmetic exactly as
//     dequant_ref::f16_to_f32 (subnormal d -> mant * 2^-24), so no FTZ / half
//     denorm mode of the hardware converter is involved;
//   * y = (d * (ls - 32)) * kvalue, the host product order; d has <= 11
//     significant bits, |ls - 32| <= 32 (1..6 bits), |kvalue| <= 127 (7 bits),
//     so every product is exact in f32 (<= 24 bits) and never subnormal
//     (|y| >= 2^-24 or 0): any FTZ, reassociation or fast-math leaves it exact.
//     The sign of a zero is the xor of the factor signs in either order.
//
// Launch: one work-item per output float (global = n_rows * hidden, exactly;
// WG 256 divides it because hidden % 256 == 0), so stores are fully coalesced
// and no bounds guard is needed. A row whose id is outside [0, vocab) is
// filled with quiet NaN and reads no weight byte (the caller guarantees
// ids < vocab; this keeps a broken id loud and in bounds).
// Returns 0, -4 on bad arguments (nothing launched), -1/-2/-3 on exceptions.
// =============================================================================

namespace laiath_kg1_iq4xs {
constexpr int QK_K = 256;
constexpr int BLOCK_BYTES = 136;  // d f16, scales_h u16, scales_l[4], qs[128]

// Bit-for-bit dequant_ref::f16_to_f32.
inline float f16_bits_to_f32(uint32_t h) {
    const uint32_t sign = (h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ff;
    if (exp == 0) {
        const float v = (float)mant * (1.0f / 16777216.0f);  // 2^-24, exact
        return sign ? -v : v;
    }
    if (exp == 31) return sycl::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    return sycl::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}
}  // namespace laiath_kg1_iq4xs

extern "C" LAIATH_API
int laiath_dequant_gather_rows_iq4_xs(
    const void* weight_base,
    const int*  ids_device,
    int         n_rows,
    float*      dst,
    int         hidden_size,
    int         vocab)
{
    using namespace laiath_kg1_iq4xs;
    if (weight_base == nullptr || ids_device == nullptr || dst == nullptr) return -4;
    if (n_rows < 0 || hidden_size <= 0 || hidden_size % QK_K != 0 || vocab <= 0) return -4;
    if (n_rows == 0) return 0;
    try {
        static std::atomic<bool> tier_logged{false};
        if (!tier_logged.exchange(true)) {
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=embed_gather dtype=IQ4_XS tier=fast kernel=kg1_rows\n");
        }
        auto& q = get_queue();
        const size_t hidden = (size_t)hidden_size;
        const size_t bytes_per_row = (hidden / QK_K) * BLOCK_BYTES;
        const size_t total = (size_t)n_rows * hidden;
        const uint8_t* weight = reinterpret_cast<const uint8_t*>(weight_base);
        constexpr int WG = 256;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(total, WG),
                [=](sycl::nd_item<1> item) {
                    constexpr int8_t KV[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                               1, 13, 25, 38, 53, 69, 89, 113};
                    const size_t e = item.get_global_id(0);
                    const size_t r = e / hidden;
                    const size_t c = e - r * hidden;
                    const int id = ids_device[r];
                    if (id < 0 || id >= vocab) {
                        dst[e] = sycl::bit_cast<float>(0x7fc00000u);
                        return;
                    }
                    const uint8_t* blk = weight + (size_t)id * bytes_per_row + (c / QK_K) * BLOCK_BYTES;
                    const int k = (int)(c % QK_K);
                    const int ib = k >> 5;  // 32-value sub-block
                    const int j = k & 31;
                    const float d = f16_bits_to_f32((uint32_t)blk[0] | ((uint32_t)blk[1] << 8));
                    const uint32_t scales_h = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8);
                    const uint32_t ls = (((uint32_t)blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf)
                                      | (((scales_h >> (2 * ib)) & 3u) << 4);
                    const float dl = d * (float)((int)ls - 32);
                    const uint32_t qb = blk[8 + ib * 16 + (j & 15)];
                    const uint32_t nib = (j < 16) ? (qb & 0xf) : (qb >> 4);
                    dst[e] = dl * (float)KV[nib];
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_rows_iq4_xs error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_rows_iq4_xs error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] dequant_gather_rows_iq4_xs unknown foreign exception\n");
        return -3;
    }
}
