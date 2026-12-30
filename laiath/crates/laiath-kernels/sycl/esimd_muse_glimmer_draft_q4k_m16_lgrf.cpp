// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer DFlash2 drafter Q4_K m-row GEMV, LGRF DLL (grf_size<256>). New symbol:
//   laiath_muse_glimmer_draft_q4k_m16_lgrf
// Same argument list, SOA layout and result layout as the shared flat entry laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf
// (esimd_dpas_ggemv_q4_k_m_lgrf.cpp): d fp16 [nrows * ncols/256], dmin fp16 [same], scales u8 [same * 12], qs u8
// [same * 128], input bf16 [m, ncols] row-major, output f32 [m, nrows] row-major.
// Serves only the five drafter projection shapes (nrows x ncols, called at m = 16 by the drafter block):
//   19968 x 6656 (ffn gate, ffn up), 6656 x 19968 (ffn down), 1024 x 6656 (attn k, attn v), 4096 x 6656 (attn q),
//   6656 x 4096 (attn output).
// rc 0 ok; -1 declined before any launch (another shape, m outside 1..16, a null pointer, a pointer not 4-byte
// aligned; output untouched; the caller then runs the shared entry); -2..-4 on an exception. An output that is not
// 16-byte aligned runs the shared entry inside this entry (same bits as calling it directly).
//
// Existing entry considered: laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf (one thread per 8 rows, the whole K walked by
// that thread). On the drafter shapes it launches 128 to 2496 threads that each walk 16 to 78 super-blocks in series,
// with about 13 scalar loads per row per super-block for d, dmin and the 12 scale bytes; it stays shared (qwen verify,
// MTP, dspine and every other caller keep it) and this file does not edit it.
//
// Work split (Kernel<S, T>): a work-group of S * T <= 32 threads owns T row tiles of 8 rows; the S threads of a tile
// split the tile's ncols/256 super-blocks into S contiguous slices ([s*B/S, (s+1)*B/S), B = ncols/256), each thread
// walks its slice with the arithmetic of the shared entry: per super-block the 8 rows are dequantised to fp16
// (w = q * (d*sc) - dmin*mn in f32, then fp16) and 16 DPAS calls dpas<8,8,float,float,fp16,fp16> accumulate
// acc[n*16 + r] += W[n, k..k+16) . X[r, k..k+16) with the bf16 input upcast to f32 then fp16 (lsc gather in VNNI
// order). Loads per super-block: one 128-byte block load per row, one 8-lane gather each for d, dmin (32-bit words,
// the 16-bit half picked per lane) and one 3-dword gather for the scales (8 lanes); the next super-block's loads are
// issued before the current one is computed (double buffer). The S partial 16 x 8 tiles go to SLM and the S threads
// of the tile add them in slice order p_0 + p_1 + ... + p_{S-1} (fixed order, no atomics), 8 columns per vector, and
// store 8 consecutive floats per row.
//
// NUMERICS: the dequantised fp16 weights, the fp16 input and the DPAS f32 accumulation inside one slice are the shared
// entry's; only the K-order of the f32 sums differs (S slice sums added in slice order instead of one running sum), so
// results are within f32 rounding of the shared entry, not bit-identical to it. For a fixed shape the work split is a
// compile-time constant of the shape table below, so every output element has one fixed operation sequence: byte-
// identical reruns, and row r depends only on input row r (DPAS columns are independent; padding rows >= m read row 0
// and are not stored), so it does not depend on m, on the verify width or on the other rows.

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

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);
// Shared flat entry (same LGRF DLL, esimd_dpas_ggemv_q4_k_m_lgrf.cpp): the unaligned-output fallback.
extern "C" int laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(
    const void* d_base, const void* dmin_base, const void* scales_base, const void* qs_base,
    const uint16_t* input, float* output, int nrows, int ncols, int m);

namespace mg_dq4 {

namespace esimd  = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx    = sycl::ext::intel::esimd::xmx;
namespace sexp   = sycl::ext::oneapi::experimental;
namespace iexp   = sycl::ext::intel::experimental;
using esimd::simd;
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int QK_K = 256;  // Q4_K super-block K
constexpr int QS   = 128;  // nibble bytes per super-block
constexpr int SCB  = 12;   // packed scale bytes per super-block
constexpr int MT   = 16;   // DPAS M (input rows, B operand lanes)
constexpr int NT   = 8;    // DPAS N (weight rows per tile, A operand repeat)
constexpr int KS   = 16;   // DPAS K per call (fp16)

inline sycl::queue& queue() {
    void* p = laiath_get_active_queue_ptr();
    if (!p) {
        std::fprintf(stderr, "[LAIATH-LGRF mg_draft_q4k_m16] FATAL: main DLL active queue is null\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(p);
}

// Loads of one super-block for the 8 rows of a tile: nibbles (row r at q[r*128 ..]), the 3 scale dwords per row
// (sc[e*8 + r], lsc gather order), and the 32-bit words holding d and dmin of each row.
struct Blk {
    simd<uint8_t, NT * QS> q;
    simd<uint32_t, 3 * NT> sc;
    simd<uint32_t, NT> d;
    simd<uint32_t, NT> dm;
};

ESIMD_INLINE void load_blk(Blk& b, const uint8_t* qs, const uint32_t* sc32, const uint32_t* d32, const uint32_t* dm32,
                           uint32_t bi0, uint32_t bpr) {
    simd<uint32_t, NT> bi = simd<uint32_t, NT>(0, 1) * bpr + bi0;
#pragma unroll
    for (int r = 0; r < NT; ++r)
        b.q.template select<QS, 1>(r * QS) =
            esimd::block_load<uint8_t, QS>(qs + (size_t)(bi0 + (uint32_t)r * bpr) * QS);
    b.sc = xesimd::lsc_gather<uint32_t, 3, xesimd::lsc_data_size::u32, xesimd::cache_hint::cached,
                              xesimd::cache_hint::cached, NT, uint32_t>(sc32, bi * (uint32_t)SCB);
    simd<uint32_t, NT> woff = (bi * 2u) & ~3u;
    b.d  = esimd::gather<uint32_t, NT>(d32, woff);
    b.dm = esimd::gather<uint32_t, NT>(dm32, woff);
}

// fp16 bits (low or high half of each lane's word, by the parity of the super-block index) -> f32.
ESIMD_INLINE simd<float, NT> half_of(simd<uint32_t, NT> w, uint32_t sh) {
    simd<uint16_t, NT> bits = (w >> sh) & 0xFFFFu;
    simd<fp16, NT> h = bits.template bit_cast_view<fp16>();
    return simd<float, NT>(h);
}

// One super-block of the tile: dequantise and accumulate into acc. k0 = first K element of the super-block.
// PK: the input is the packed fp16 copy (see pack below), one 512-byte block load per DPAS; otherwise the bf16 input
// rows are gathered in VNNI order and converted bf16 -> f32 -> fp16 (the same fp16 values the pack writes).
template <bool PK>
ESIMD_INLINE void compute_blk(simd<float, NT * MT>& acc, Blk& b, uint32_t bi0, const uint32_t* in32,
                              const fp16* pk, simd<uint32_t, MT> roff, uint32_t k0) {
    // Per-row d, dmin: the half of the word at bi*2 & ~3 that holds row r's value. ncols/256 is even for every
    // served shape, so bi0 + r*bpr has the parity of bi0 on every row.
    const uint32_t sh = (bi0 & 1u) * 16u;
    simd<float, NT> df = half_of(b.d, sh);
    simd<float, NT> dmf = half_of(b.dm, sh);
    // Scale bytes: byte k of the 12 is (word k/4 >> 8*(k%4)) & 0xff, per row lane.
    simd<uint32_t, NT> w0 = b.sc.template select<NT, 1>(0);
    simd<uint32_t, NT> w1 = b.sc.template select<NT, 1>(NT);
    simd<uint32_t, NT> w2 = b.sc.template select<NT, 1>(2 * NT);
    auto byte = [&](int k) -> simd<uint32_t, NT> {
        simd<uint32_t, NT> w = (k < 4) ? w0 : ((k < 8) ? w1 : w2);
        return (w >> (uint32_t)(8 * (k % 4))) & 0xFFu;
    };
    simd<float, 8 * NT> ds, dmn;  // [sub-block j][row r]
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        simd<float, NT> scj = byte(j) & 63u;
        simd<float, NT> mnj = byte(j + 4) & 63u;
        ds.template select<NT, 1>(j * NT) = df * scj;
        dmn.template select<NT, 1>(j * NT) = dmf * mnj;
    }
#pragma unroll
    for (int j = 4; j < 8; ++j) {
        simd<float, NT> scj = (byte(j + 4) & 0x0Fu) | ((byte(j - 4) >> 6u) << 4u);
        simd<float, NT> mnj = (byte(j + 4) >> 4u) | ((byte(j) >> 6u) << 4u);
        ds.template select<NT, 1>(j * NT) = df * scj;
        dmn.template select<NT, 1>(j * NT) = dmf * mnj;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        // 64 K elements (sub-blocks 2c, 2c+1) of the 8 rows: w[r*64 + i] = K element c*64 + i of row r.
        simd<fp16, NT * 64> w;
#pragma unroll
        for (int r = 0; r < NT; ++r) {
            simd<uint8_t, 32> chunk = b.q.template select<32, 1>(r * QS + c * 32);
            simd<uint8_t, 32> lo_u = chunk & (uint8_t)0x0F;
            simd<uint8_t, 32> hi_u = chunk >> 4;
            const float ds_lo = ds[(2 * c) * NT + r];
            const float dm_lo = dmn[(2 * c) * NT + r];
            const float ds_hi = ds[(2 * c + 1) * NT + r];
            const float dm_hi = dmn[(2 * c + 1) * NT + r];
            simd<float, 32> lo_f = lo_u;
            simd<float, 32> hi_f = hi_u;
            simd<float, 32> lo_w = lo_f * ds_lo - dm_lo;
            simd<float, 32> hi_w = hi_f * ds_hi - dm_hi;
            w.template select<32, 1>(r * 64) = simd<fp16, 32>(lo_w);
            w.template select<32, 1>(r * 64 + 32) = simd<fp16, 32>(hi_w);
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            simd<fp16, NT * KS> a;
#pragma unroll
            for (int r = 0; r < NT; ++r)
                a.template select<KS, 1>(r * KS) = w.template select<KS, 1>(r * 64 + kk * KS);
            const uint32_t kc = k0 + (uint32_t)(c * 64 + kk * KS);
            simd<fp16, MT * KS> bt;
            if constexpr (PK) {
                bt = esimd::block_load<fp16, MT * KS>(pk + (size_t)kc * MT);
            } else {
                simd<uint32_t, MT * 8> raw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
                    xesimd::cache_hint::cached, xesimd::cache_hint::cached, MT, uint32_t>(in32, roff + kc * 2u);
                simd<bf16, MT * KS> bin = raw.template bit_cast_view<bf16>();
                simd<float, MT * KS> bf = bin;
                bt = simd<fp16, MT * KS>(bf);
            }
            acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, bt, a);
        }
    }
}

// S threads per row tile (K slices), T row tiles per work-group; PK: read the packed fp16 input.
template <int S, int T, bool PK>
struct Kernel {
    static_assert(S >= 1 && T >= 1, "S and T must be positive");
    static_assert(S * T <= 32, "at most 32 threads per work-group at grf_size<256> on B70");
    static constexpr uint32_t SLM_BYTES = (S > 1) ? (uint32_t)(T * S * NT * MT * 4) : 0u;

    const uint8_t* qs; const uint32_t* sc32; const uint32_t* d32; const uint32_t* dm32;
    const uint32_t* in32; const fp16* pk; float* out;
    int nrows, ncols, m;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (S > 1) esimd::slm_init<SLM_BYTES>();
        const int lid = (int)it.get_local_id(0);
        const int s = lid % S;
        const int t = lid / S;
        const int tile = (int)it.get_group(0) * T + t;
        const int n_base = tile * NT;
        const uint32_t bpr = (uint32_t)(ncols / QK_K);
        const uint32_t b0 = ((uint32_t)s * bpr) / S;
        const uint32_t b1 = ((uint32_t)(s + 1) * bpr) / S;
        const uint32_t rowblk = (uint32_t)n_base * bpr;

        simd<uint32_t, MT> rows(0, 1);
        rows.merge(simd<uint32_t, MT>(0u), rows >= (uint32_t)m);
        simd<uint32_t, MT> roff = rows * (uint32_t)(ncols * 2);

        simd<float, NT * MT> acc = 0.0f;
        Blk cur, nxt;
        if (b0 < b1) load_blk(cur, qs, sc32, d32, dm32, rowblk + b0, bpr);
        for (uint32_t blk = b0; blk < b1; ++blk) {
            const bool more = blk + 1 < b1;
            if (more) load_blk(nxt, qs, sc32, d32, dm32, rowblk + blk + 1, bpr);
            compute_blk<PK>(acc, cur, rowblk + blk, in32, pk, roff, blk * QK_K);
            if (more) cur = nxt;
        }

        // tr[r*8 + n] = acc[n*16 + r]
        simd<float, NT * MT> tr;
#pragma unroll
        for (int r = 0; r < MT; ++r) tr.template select<NT, 1>(r * NT) = acc.template select<NT, MT>(r);

        if constexpr (S == 1) {
#pragma unroll
            for (int r = 0; r < MT; ++r)
                if (r < m) esimd::block_store<float, NT>(out + (size_t)r * nrows + n_base, tr.template select<NT, 1>(r * NT));
        } else {
            const uint32_t pbase = (uint32_t)((t * S) * NT * MT * 4);
            esimd::slm_block_store<float, NT * MT / 2>(pbase + (uint32_t)(s * NT * MT * 4), tr.template select<64, 1>(0));
            esimd::slm_block_store<float, NT * MT / 2>(pbase + (uint32_t)(s * NT * MT * 4 + 256), tr.template select<64, 1>(64));
            esimd::barrier();
            for (int r = s; r < m; r += S) {
                simd<float, NT> v = esimd::slm_block_load<float, NT>(pbase + (uint32_t)(r * NT * 4));
#pragma unroll
                for (int ss = 1; ss < S; ++ss)
                    v += esimd::slm_block_load<float, NT>(pbase + (uint32_t)((ss * NT * MT + r * NT) * 4));
                esimd::block_store<float, NT>(out + (size_t)r * nrows + n_base, v);
            }
        }
    }
};

template <int S, int T, bool PK>
inline void launch(sycl::queue& q, const void* d, const void* dmin, const void* sc, const void* qs,
                   const uint16_t* input, const uint16_t* packed, float* output, int nrows, int ncols, int m) {
    const int tiles = nrows / NT;
    const int nwg = tiles / T;
    Kernel<S, T, PK> k{reinterpret_cast<const uint8_t*>(qs), reinterpret_cast<const uint32_t*>(sc),
                       reinterpret_cast<const uint32_t*>(d), reinterpret_cast<const uint32_t*>(dmin),
                       reinterpret_cast<const uint32_t*>(input), reinterpret_cast<const fp16*>(packed), output,
                       nrows, ncols, m};
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)nwg * S * T, (size_t)S * T), sexp::properties{iexp::grf_size<256>}, k);
    });
}

// Pack: bf16 input [m, ncols] -> fp16 [ncols/16][8][16][2] (DPAS B operand order: K pair e, input row r, 2 K
// values), rows >= m copied from row 0. One work-item per 16 K columns; the values are bf16 -> f32 -> fp16 exactly as
// the gather path of compute_blk converts them.
struct Pack {
    const uint32_t* in32; fp16* out; int ncols, m;
    void operator()(sycl::id<1> i) const SYCL_ESIMD_KERNEL {
        simd<uint32_t, MT> rows(0, 1);
        rows.merge(simd<uint32_t, MT>(0u), rows >= (uint32_t)m);
        simd<uint32_t, MT> roff = rows * (uint32_t)(ncols * 2) + (uint32_t)i[0] * (uint32_t)(KS * 2);
        simd<uint32_t, MT * 8> raw = xesimd::lsc_gather<uint32_t, 8, xesimd::lsc_data_size::u32,
            xesimd::cache_hint::cached, xesimd::cache_hint::cached, MT, uint32_t>(in32, roff);
        simd<bf16, MT * KS> bin = raw.template bit_cast_view<bf16>();
        simd<float, MT * KS> bf = bin;
        simd<fp16, MT * KS> bt = simd<fp16, MT * KS>(bf);
        esimd::block_store<fp16, MT * KS>(out + (size_t)i[0] * (MT * KS), bt);
    }
};

inline void pack(sycl::queue& q, const uint16_t* input, uint16_t* packed, int ncols, int m) {
    Pack p{reinterpret_cast<const uint32_t*>(input), reinterpret_cast<fp16*>(packed), ncols, m};
    q.submit([&](sycl::handler& h) { h.parallel_for(sycl::range<1>((size_t)(ncols / KS)), p); });
}

inline bool aligned(const void* p, uintptr_t a) { return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0; }

}  // namespace mg_dq4

namespace mg_dq4 {
inline bool shape_ok(int nrows, int ncols) {
    return (nrows == 19968 && ncols == 6656) || (nrows == 6656 && ncols == 19968) || (nrows == 1024 && ncols == 6656) ||
           (nrows == 4096 && ncols == 6656) || (nrows == 6656 && ncols == 4096);
}
// Work split per shape (S K-slices x T row tiles per work-group), measured on B70 (packed input).
template <bool PK>
inline void dispatch(sycl::queue& q, const void* d, const void* dmin, const void* sc, const void* qs,
                     const uint16_t* input, const uint16_t* packed, float* output, int nrows, int ncols, int m) {
    if (nrows == 19968)      launch<4, 4, PK>(q, d, dmin, sc, qs, input, packed, output, nrows, ncols, m);   // 26 blocks
    else if (nrows == 1024)  launch<6, 4, PK>(q, d, dmin, sc, qs, input, packed, output, nrows, ncols, m);   // 26 blocks
    else if (nrows == 4096)  launch<2, 8, PK>(q, d, dmin, sc, qs, input, packed, output, nrows, ncols, m);   // 26 blocks
    else if (ncols == 19968) launch<16, 2, PK>(q, d, dmin, sc, qs, input, packed, output, nrows, ncols, m);  // 78 blocks
    else                     launch<1, 32, PK>(q, d, dmin, sc, qs, input, packed, output, nrows, ncols, m);  // 6656 x 4096
}
}  // namespace mg_dq4

#define MG_DQ4_TRY_END(tag)                    \
    catch (const sycl::exception& e) {        \
        std::fprintf(stderr, "[LAIATH-LGRF " tag "] error: %s\n", e.what()); \
        return -2;        \
    } catch (const std::exception& e) {        \
        std::fprintf(stderr, "[LAIATH-LGRF " tag "] error: %s\n", e.what()); \
        return -3;        \
    } catch (...) {        \
        std::fprintf(stderr, "[LAIATH-LGRF " tag "] unknown foreign exception\n"); \
        return -4;        \
    }

// Pack the bf16 input [m, ncols] (m 1..16, ncols 4096, 6656 or 19968) into packed fp16 [ncols/16][256] (16 * ncols
// fp16 = 32 * ncols bytes, 16-byte aligned) for laiath_muse_glimmer_draft_q4k_m16_lgrf. rc 0 ok, -1 declined before
// any launch (packed untouched), -2..-4 on an exception.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_draft_q4k_m16_pack_lgrf(const uint16_t* input, uint16_t* packed, int ncols, int m)
{
    using namespace mg_dq4;
    if (m < 1 || m > MT) return -1;
    if (ncols != 4096 && ncols != 6656 && ncols != 19968) return -1;
    if (!input || !packed || !aligned(input, 4) || !aligned(packed, 16)) return -1;
    try {
        pack(queue(), input, packed, ncols, m);
        return 0;
    } MG_DQ4_TRY_END("mg_draft_q4k_m16_pack")
}

// GEMV. packed: null (the kernel reads the bf16 input itself) or the output of
// laiath_muse_glimmer_draft_q4k_m16_pack_lgrf for this input, ncols and m (16-byte aligned); both give the same bits.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_draft_q4k_m16_lgrf(
    const void* d_base,       // fp16 [nrows * ncols/256]
    const void* dmin_base,    // fp16 [nrows * ncols/256]
    const void* scales_base,  // u8   [nrows * ncols/256 * 12]
    const void* qs_base,      // u8   [nrows * ncols/256 * 128]
    const uint16_t* input,    // bf16 [m, ncols]
    const uint16_t* packed,   // fp16 [ncols/16, 256] packed copy of input, or null
    float* output,            // f32  [m, nrows]
    int nrows, int ncols, int m)
{
    using namespace mg_dq4;
    if (m < 1 || m > MT || !shape_ok(nrows, ncols)) return -1;
    if (!d_base || !dmin_base || !scales_base || !qs_base || !input || !output) return -1;
    if (!aligned(d_base, 4) || !aligned(dmin_base, 4) || !aligned(scales_base, 4) || !aligned(qs_base, 4) ||
        !aligned(input, 4) || !aligned(output, 4) || (packed && !aligned(packed, 16)))
        return -1;
    if (!aligned(output, 16))
        return laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(d_base, dmin_base, scales_base, qs_base, input, output,
                                                       nrows, ncols, m);
    try {
        sycl::queue& q = queue();
        if (packed) dispatch<true>(q, d_base, dmin_base, scales_base, qs_base, input, packed, output, nrows, ncols, m);
        else dispatch<false>(q, d_base, dmin_base, scales_base, qs_base, input, packed, output, nrows, ncols, m);
        return 0;
    } MG_DQ4_TRY_END("mg_draft_q4k_m16")
}
