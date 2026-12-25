// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// KD-6 DPAS MoE down GEMM, 16-row thread tile (q4e MoE prefill, Q2_0 experts, bf16 in / f32 scattered out),
// LGRF DLL half of laiath_esimd_moe_down_q2_0_dpas (esimd_q2_0.cpp). The main-DLL FFI entry validates the
// arguments and calls laiath_esimd_moe_down_q2_0_dpas_lgrf for nrows % 16 == 0, ncols >= 128 and a 64-byte
// aligned input (the q4e expert down 2560 x 640 on the s.gu_bf16 buffer base); other calls keep
// Q2_0DownDpasKernel<4> in the main DLL.
//
// This TU is in the LGRF DLL because its spir64 (JIT) image is linked from the TU objects directly, so the B70 JIT
// honours the kernel's grf_size<256> property (acc + blk of 16 rows x 64 tokens = 8 KB); in the main DLL's
// -fsycl-link image the property is dropped.
//
// Kernel (kernel_optimizer run ko-q4e-down-q20-r1, node 1), delta on Q2_0DownDpasKernel<4>:
//   * one thread = 16 consecutive output rows (two 8-row DPAS M-blocks sharing each input b_tile) x up to 64
//     pairs of one tile, so input loads and output store messages per output element halve;
//   * the input b_tile (16 tokens x 8 u32 k-pairs) is one transposed 2D block load from a surface whose height
//     ends at the chunk's last pair (rows past it read as 0 and are never stored) instead of a 16-address gather;
//   * the 16 rows' 18-byte blocks are gathered as 9 u16 words each (no padding words), next block prefetched into
//     registers; the live 16-token group count is a compile-time ladder (1..4), so the block loop has no group
//     branches.
// Per-element K order (zeroed blk, 4 k-steps ascending, acc += blk * d), the exact bf16 (code - 1) weight values
// and the fp32 accumulate are those of Q2_0DownDpasKernel: output bit-identical to it (ULT: max rel err 0 on the
// focus and three support cases; R2R test r2r_kd6_down_q2_0_dpas_16row hash equal to the 97cb6ad6b kernel).
// No SLM, no barrier, no atomics.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#pragma clang fp reciprocal(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdio>
#include <cstdint>
#include <exception>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

using namespace sycl::ext::intel::esimd;

namespace {

namespace q2x = sycl::ext::intel::experimental::esimd;
namespace q2xmx = sycl::ext::intel::esimd::xmx;
using q2_bf16 = sycl::ext::oneapi::bfloat16;

constexpr int QK2_0 = 64;              // elements per Q2_0 block (esimd_q2_0.cpp)
constexpr int Q2_0_BLOCK_BYTES = 18;   // { fp16 d; uint8 qs[16]; }
constexpr int PW9 = 9;                 // real u16 words per row-block: d + 8 qs words
constexpr int DN_ROWS = 16;            // output rows per thread
constexpr int DN_TOK = 64;             // pairs per thread chunk (4 x 16-token groups)

// The 16 rows' block bb as 144 u16 words (row r word wi at r * 9 + wi); lanes 144..159 re-read word 143 (row 15,
// word 8: inside the block).
ESIMD_INLINE simd<uint16_t, 160> load_bw16(const uint16_t* wbase, uint32_t row_bytes, int bb) {
    simd<uint16_t, 160> r16;
    const uint32_t bo = (uint32_t)bb * Q2_0_BLOCK_BYTES;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        simd<uint32_t, 32> i(32 * j, 1);
        i.merge(simd<uint32_t, 32>(143), i > 143u);
        simd<uint32_t, 32> r = i / PW9;
        simd<uint32_t, 32> wi = i - r * PW9;
        r16.template select<32, 1>(32 * j) = gather<uint16_t, 32>(wbase, r * row_bytes + wi * 2u + bo);
    }
    return r16;
}

// One chunk of tc pairs (rows row0 .. row0 + tc - 1 of `in`) with TL = ceil(tc / 16) live 16-token groups.
template <int TL>
ESIMD_INLINE void down16_chunk(const uint16_t* in, const int* out_idx, float* out, const uint16_t* wbase,
                               int nrows, int nb, uint32_t row_bytes, uint32_t x_pitch, int n0, int row0,
                               int tc, int tend_row, const simd<uint16_t, 128>& shf) {
    static_assert(TL >= 1 && TL <= DN_TOK / 16, "down16_chunk: TL (live 16-token groups) must be 1..4");
    // acc / blk layout: [h (2)][tt (TL)][128]; element n * 16 + m = C[token m, row n0 + 8h + n]
    simd<float, 256 * TL> acc(0.0f);
    simd<uint16_t, 160> bw_nx = load_bw16(wbase, row_bytes, 0);
#pragma unroll 2
    for (int b = 0; b < nb; ++b) {
        simd<uint16_t, 160> bw = bw_nx;
        if (b + 1 < nb) bw_nx = load_bw16(wbase, row_bytes, b + 1);
        simd<float, 128> d128[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            simd<uint16_t, 8> dbits = bw.template select<8, PW9>(h * 8 * PW9);
            simd<sycl::half, 8> dh = dbits.template bit_cast_view<sycl::half>();
            simd<float, 8> d8 = dh;
            d128[h] = d8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
        }
        simd<float, 256 * TL> blk(0.0f);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            // elements 16s .. 16s+15 of each row = qs words 2s, 2s+1 (block words 1+2s, 2+2s)
            simd<q2_bf16, 128> a_t[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                simd<uint16_t, 16> ws = bw.template replicate_vs_w_hs<8, PW9, 2, 1>(h * 8 * PW9 + 1 + 2 * s);
                simd<uint16_t, 128> wx = ws.template replicate_vs_w_hs<16, 1, 8, 0>(0);
                simd<uint16_t, 128> code = (wx >> shf) & 3;
                simd<float, 128> cv = simd<float, 128>(code) - 1.0f;   // exact in bf16
                simd<uint16_t, 128> ab = cv.template bit_cast_view<uint16_t>().template select<128, 2>(1);
                a_t[h] = ab.template bit_cast_view<q2_bf16>();
            }
#pragma unroll
            for (int tt = 0; tt < TL; ++tt) {
                // 16 pair rows x 8 u32 (16 bf16 k values), transposed: raw[j * 16 + m] = k-pair j of pair m.
                // Surface = rows [0, tend_row) of `in`: pairs past the chunk end read as 0.
                simd<uint32_t, 128> raw = q2x::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
                    q2x::cache_hint::cached, q2x::cache_hint::cached>(
                    (const uint32_t*)in, x_pitch - 1u, (uint32_t)tend_row - 1u, x_pitch - 1u,
                    b * 32 + s * 8, row0 + tt * 16);
                simd<q2_bf16, 256> b_t = raw.template bit_cast_view<q2_bf16>();
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int o = (h * TL + tt) * 128;
                    blk.template select<128, 1>(o) =
                        q2xmx::dpas<8, 8, float, float, q2_bf16, q2_bf16>(
                            simd<float, 128>(blk.template select<128, 1>(o)), b_t, a_t[h]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int tt = 0; tt < TL; ++tt) {
                const int o = (h * TL + tt) * 128;
                acc.template select<128, 1>(o) += blk.template select<128, 1>(o) * d128[h];
            }
        }
    }
    // Groups 0 .. TL-2 are full (TL = ceil(tc / 16)); the last one stores its tc - (TL-1)*16 live pairs.
#pragma unroll
    for (int tt = 0; tt < TL; ++tt) {
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (tt < TL - 1 || m < tc - (TL - 1) * 16) {
                const int orow = out_idx[row0 + tt * 16 + m];
                simd<float, 16> o16;
                o16.template select<8, 1>(0) = acc.template select<8, 16>(tt * 128 + m);
                o16.template select<8, 1>(8) = acc.template select<8, 16>((TL + tt) * 128 + m);
                block_store<float, 16>(out + (size_t)orow * nrows + n0, o16);
            }
        }
    }
}

struct Q2_0DownDpas16Kernel {
    const void* const* w_ptrs;
    const int* tiles;           // n_tiles x {slot, off, nt}
    const uint16_t* in;         // bf16 [n_pairs, ncols], 64-byte aligned
    const int* out_idx;         // [n_pairs] output row of sorted pair i
    float* out;                 // f32 [*, nrows]
    int nrows, ncols, wg_per_tile;

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const int lid = (int)item.get_local_id(0);
        const int local = (int)item.get_local_range(0);
        const int wg = (int)item.get_group(0);
        const int ti = wg / wg_per_tile;
        const int n0 = ((wg - ti * wg_per_tile) * local + lid) * DN_ROWS;   // < nrows by launch shape
        const int slot = tiles[3 * ti + 0];
        const int off = tiles[3 * ti + 1];
        const int nt = tiles[3 * ti + 2];
        if (nt <= 0) return;
        const uint8_t* w = (const uint8_t*)w_ptrs[slot];
        if (w == nullptr) {
#pragma unroll 1
            for (int t = 0; t < nt; ++t)
                block_store<float, 16>(out + (size_t)out_idx[off + t] * nrows + n0, simd<float, 16>(0.0f));
            return;
        }
        const int nb = ncols / QK2_0;
        const uint32_t row_bytes = (uint32_t)nb * Q2_0_BLOCK_BYTES;
        const uint16_t* wbase = (const uint16_t*)(w + (size_t)n0 * row_bytes);
        const uint32_t x_pitch = (uint32_t)ncols * 2u;
        simd<uint16_t, 128> e128(0, 1);
        const simd<uint16_t, 128> shf = (e128 & 7) * 2;
#pragma unroll 1
        for (int t0 = 0; t0 < nt; t0 += DN_TOK) {
            const int tc = (nt - t0) < DN_TOK ? (nt - t0) : DN_TOK;
            const int live = (tc + 15) >> 4;
            const int row0 = off + t0;
            if (live == 4)      down16_chunk<4>(in, out_idx, out, wbase, nrows, nb, row_bytes, x_pitch, n0, row0, tc, row0 + tc, shf);
            else if (live == 3) down16_chunk<3>(in, out_idx, out, wbase, nrows, nb, row_bytes, x_pitch, n0, row0, tc, row0 + tc, shf);
            else if (live == 2) down16_chunk<2>(in, out_idx, out, wbase, nrows, nb, row_bytes, x_pitch, n0, row0, tc, row0 + tc, shf);
            else                down16_chunk<1>(in, out_idx, out, wbase, nrows, nb, row_bytes, x_pitch, n0, row0, tc, row0 + tc, shf);
        }
    }
};

#ifdef LAIATH_Q2_0_NEGCTRL
// Negative control: a 5-group chunk (TL past the 64-pair thread chunk) must not compile.
template void down16_chunk<5>(const uint16_t*, const int*, float*, const uint16_t*, int, int, uint32_t, uint32_t,
                              int, int, int, int, const simd<uint16_t, 128>&);
#endif

}  // namespace

// Called only by laiath_esimd_moe_down_q2_0_dpas (main DLL) after its argument checks, with the active queue,
// nrows % 16 == 0, ncols >= 128 (with the main entry's (off+t) * ncols * 2 < 2^32 contract this keeps every pair
// row below the 2D-load surface height limit 2^24) and in_bf16 64-byte aligned (2D block-load surface base).
// Returns 0, -1/-2/-3, -4 bad shape.
extern "C" LAIATH_LGRF_API int laiath_esimd_moe_down_q2_0_dpas_lgrf(
    void* queue, const void* const* w_ptrs, const int* tiles, int n_tiles, const void* in_bf16, const int* out_idx,
    float* output, int nrows, int ncols) {
    try {
        if (n_tiles <= 0) return 0;
        if (queue == nullptr || nrows <= 0 || (nrows % DN_ROWS) != 0 || ncols < 2 * QK2_0 || (ncols % QK2_0) != 0 ||
            (reinterpret_cast<uintptr_t>(in_bf16) & 63u) != 0) {
            std::fprintf(stderr, "[LAIATH-LGRF] q2_0 down dpas16: bad args nrows=%d ncols=%d\n", nrows, ncols);
            return -4;
        }
        sycl::queue& q = *static_cast<sycl::queue*>(queue);
        const int row_groups = nrows / DN_ROWS;
        int local = 1;
        for (int l = 4; l > 1; l >>= 1)
            if (row_groups % l == 0) { local = l; break; }
        const int wg_per_tile = row_groups / local;
        const size_t groups = (size_t)n_tiles * (size_t)wg_per_tile;
        sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(groups * local, local), props,
                           Q2_0DownDpas16Kernel{w_ptrs, tiles, (const uint16_t*)in_bf16, out_idx, output,
                                                nrows, ncols, wg_per_tile});
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] q2_0 down dpas16 error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] q2_0 down dpas16 error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] q2_0 down dpas16 unknown foreign exception\n");
        return -3;
    }
}
