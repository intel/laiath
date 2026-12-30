// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer prefill dense IQ3_XXS GEMM for the LGRF DLL (kernel_optimizer run mg-s1p-r3-prefill-gemm-a, node 3;
// its build switches are fixed to the measured defaults: fence before every named-barrier arrive, thread map
// tm = t / 2, tn = t % 2).
// New symbol:
//   laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in   (argument list of laiath_onednn_prefill_dense_iq_f32in,
//       prefill_gemm_quant.cpp; muse_glimmer/layer.rs proj() calls it first for dtype 18 when seq_q > 1)
// out[m][n] = sum_k x[m][k] * W[n][k], fp32 x [M, K] and out [M, N] row-major, out overwritten. W is IQ3_XXS read in
// place exactly as GGUF stores it ([N, K / 256] blocks of 98 B: fp16 d, qs[64], 8 x u32 aux), decoded as
// d * (0.5 + s) * 0.5 * grid * sign with the grid of dequant_matvec_iq.cpp (IQ_IQ3XXS_GRID).
//
// Served: dtype 18, grain 256, M >= 2 (any M: the decline never depends on M), (N, K) one of (19968, 6656),
// (6656, 19968), (4096, 6656), (6656, 4096); packed 4-byte aligned, input and output 64-byte aligned (block loads
// and 2D stores). Anything else returns 1 before any launch and writes nothing: the caller runs the existing entry.
//
// Per 512-row slice of M (slices at rows 0, 512, 1024, ...; the last one holds the remaining 1..512 rows):
//   1. cast kernel: the slice's fp32 rows -> bf16 (RNE) into a process-wide scratch of 512 x 19968 bf16 (20 MB,
//      allocated once on the first served call, sized for the largest served K, never grown).
//   2. GEMM kernel: grid N / 128 work-groups of 32 threads (16 M x 2 N), WG tile 512 M x 128 N, thread tile
//      32 M x 64 N (4 x 4 dpas<8,8> bf16 x bf16 -> f32). The 32 threads together decode a 128 N x 128 K slice of
//      the weights into SLM as bf16 in hand-packed VNNI order (3-deep ring of 32 KB, one named barrier per 128-k
//      step); every weight is decoded once per slice. A is read with lsc_load_2d on a surface of height = slice
//      rows, so rows past the slice load as zero and the tail rows run the same code; the 2D store clips them.
//   Slices run back to back on the in-order queue, so one scratch slice buffer serves them all.
// Row invariance: each output element is one fixed ascending-k DPAS chain (no split-K, no atomics); a row's result
// does not depend on M, its slice or its position in the tile (fp contract / reassociate off below). The
// slicing is bitwise row-identical to one launch over all row tiles (the same code runs per 512-row tile).
// Serialisation: a process-wide mutex is held from the scratch check to the last submit of a call, so two host
// threads cannot interleave cast / GEMM launches over the one scratch on the in-order queue.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

namespace mgpg {
using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx_ns = sycl::ext::intel::esimd::xmx;
namespace sexp = sycl::ext::oneapi::experimental;
namespace iexp = sycl::ext::intel::experimental;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr uint32_t GRID[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

constexpr int SLICE_M = 512;                     // rows per launch (one WG row tile)
constexpr int MAX_K = 19968;                     // largest served K: sizes the bf16 x scratch
constexpr uint32_t BUFB = 32768;                 // one B buffer: 128 N x 128 K bf16 (3-deep ring)
constexpr uint32_t SLM_GRID = 3 * BUFB;          // 256 x u32 (4 grid bytes)
constexpr uint32_t SLM_SIGN = SLM_GRID + 1024;   // 128 x u32: sign bits of 8 weights spread so (E << (3 - m)) & 0x80008000 is the pair-m mask
constexpr uint32_t SLM_TOTAL = SLM_SIGN + 512;

// Raw data of one 256-k block for the two 32-k groups this thread decodes (group gq of half 0 and group 4+gq of half 1):
// 3 dwords of qs each (incl. the alignment dwords), 2 dwords of aux each, the dword holding d.
struct Raw {
    simd<uint32_t, 48> qa, qb;
    simd<uint32_t, 32> aa, ab;
    simd<uint32_t, 16> d;
};
struct Prep {
    simd<uint32_t, 16> q0, q1, aux;
    simd<float, 16> db;
};

template <int NE>
ESIMD_INLINE simd<uint32_t, 16 * NE> gat(const uint32_t* w32, simd<uint32_t, 16> off) {
    return xesimd::lsc_gather<uint32_t, NE, xesimd::lsc_data_size::u32, xesimd::cache_hint::cached,
                              xesimd::cache_hint::cached, 16, uint32_t>(w32, off);
}

ESIMD_INLINE Raw load_block(const uint32_t* w32, simd<uint32_t, 16> rowoff, int blk, int gq) {
    const uint32_t bo = (uint32_t)blk * 98u;
    const uint32_t odd = (uint32_t)blk & 1u;
    const uint32_t bq0 = ((bo + 2u + 8u * (uint32_t)gq) & ~3u) - (odd ? 4u : 0u);
    const uint32_t bq1 = ((bo + 2u + 32u + 8u * (uint32_t)gq) & ~3u) - (odd ? 4u : 0u);
    const uint32_t ba0 = ((bo + 66u + 4u * (uint32_t)gq) & ~3u) - (odd ? 4u : 0u);
    const uint32_t ba1 = ((bo + 66u + 16u + 4u * (uint32_t)gq) & ~3u) - (odd ? 4u : 0u);
    Raw r;
    r.qa = gat<3>(w32, rowoff + bq0);
    r.qb = gat<3>(w32, rowoff + bq1);
    r.aa = gat<2>(w32, rowoff + ba0);
    r.ab = gat<2>(w32, rowoff + ba1);
    r.d = gat<1>(w32, rowoff + (bo & ~3u));
    return r;
}

// Prep for the thread's group of half hs (0/1) of block blk: q0/q1 = the 8 grid indices, aux word, per-row scale.
ESIMD_INLINE Prep prep(const Raw& r, int blk, int hs) {
    const uint32_t bo = (uint32_t)blk * 98u;
    const uint32_t odd = (uint32_t)blk & 1u;
    const uint32_t msk = odd ? 0u : 0xffffu;
    const uint32_t hsh = odd ? 0u : 16u;
    const uint32_t dsh = (bo & 2u) * 8u;
    simd<uint32_t, 48> qs = hs ? r.qb : r.qa;
    simd<uint32_t, 32> as = hs ? r.ab : r.aa;
    simd<uint32_t, 16> x0 = qs.template select<16, 1>(0);
    simd<uint32_t, 16> x1 = qs.template select<16, 1>(16);
    simd<uint32_t, 16> x2 = qs.template select<16, 1>(32);
    Prep p;
    p.q0 = ((x0 >> 16) & msk) | (x1 << hsh);
    p.q1 = ((x1 >> 16) & msk) | (x2 << hsh);
    simd<uint32_t, 16> a0 = as.template select<16, 1>(0);
    simd<uint32_t, 16> a1 = as.template select<16, 1>(16);
    p.aux = ((a0 >> 16) & msk) | (a1 << hsh);
    simd<uint32_t, 16> dw = (r.d >> dsh) & 0xffffu;
    simd<uint16_t, 16> d16 = convert<uint16_t>(dw);
    simd<sycl::half, 16> dh = d16.template bit_cast_view<sycl::half>();
    simd<float, 16> df = dh;
    simd<float, 16> sf = convert<float>(p.aux >> 28);
    p.db = ((sf + 0.5f) * df) * 0.5f;
    return p;
}

// Sign group L of the 32-weight group, split in two so the two dependent SLM lookups can be issued ahead.
struct DG {
    simd<uint32_t, 32> G32;
    simd<uint32_t, 16> E;
};
ESIMD_INLINE DG dec_gather(const Prep& p, int L) {
    const int j0 = 2 * L, j1 = 2 * L + 1;
    simd<uint32_t, 32> goff;
    simd<uint32_t, 16> qa = (j0 < 4) ? p.q0 : p.q1;
    const int b0 = j0 & 3, b1 = j1 & 3;
    simd<uint32_t, 16> i0 = (b0 == 0) ? ((qa << 2) & 0x3fcu) : ((qa >> (8 * b0 - 2)) & 0x3fcu);
    simd<uint32_t, 16> i1 = (b1 == 0) ? ((qa << 2) & 0x3fcu) : ((qa >> (8 * b1 - 2)) & 0x3fcu);
    goff.template select<16, 1>(0) = i0 + SLM_GRID;
    goff.template select<16, 1>(16) = i1 + SLM_GRID;
    DG g;
    g.G32 = slm_gather<uint32_t, 32>(goff);
    simd<uint32_t, 16> s7 = (p.aux >> (7 * L)) & 127u;
    g.E = slm_gather<uint32_t, 16>((s7 << 2) + SLM_SIGN);
    return g;
}
ESIMD_INLINE void dec_store(const Prep& p, DG g, int L, uint32_t wr) {
    simd<uint8_t, 128> gb = g.G32.template bit_cast_view<uint8_t>();
    simd<uint32_t, 64> out;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int jj = m >> 1, e0 = (m & 1) * 2;
        simd<uint8_t, 16> c0 = gb.template select<16, 4>(jj * 64 + e0);
        simd<uint8_t, 16> c1 = gb.template select<16, 4>(jj * 64 + e0 + 1);
        simd<float, 16> f0 = convert<float>(c0) * p.db;
        simd<float, 16> f1 = convert<float>(c1) * p.db;
        simd<bf16, 16> b0 = f0;
        simd<bf16, 16> b1 = f1;
        simd<bf16, 32> pk;
        pk.template select<16, 2>(0) = b0;
        pk.template select<16, 2>(1) = b1;
        simd<uint32_t, 16> pu = pk.template bit_cast_view<uint32_t>();
        out.template select<16, 1>(m * 16) = pu ^ ((g.E << (3 - m)) & 0x80008000u);
    }
    slm_block_store<uint32_t, 64>(wr + (uint32_t)L * 256u, out);
}

ESIMD_INLINE void nb_arrive() {
    fence<fence_mask::local_barrier>();
    __esimd_nbarrier_arrive(0, 0, 32, 32);
}
ESIMD_INLINE void nb_wait() { __esimd_nbarrier(0, 0, 0); }

ESIMD_INLINE xesimd::config_2d_mem_access<uint16_t, 16, 8, 1> mkpay(const uint16_t* xb, int K, int M, int y0) {
    return xesimd::config_2d_mem_access<uint16_t, 16, 8, 1>(xb, (uint32_t)K * 2u - 1u, (uint32_t)M - 1u,
                                                            (uint32_t)K * 2u - 1u, 0u, (uint32_t)y0);
}

struct GemmKernel {
    const uint8_t* w;
    const uint16_t* xb;     // bf16 [M, K]
    float* y;               // f32 [M, N]
    int M, N, K;            // M = rows of this launch (1..512)
    uint32_t rowbytes;

    template <bool ACT>
    ESIMD_INLINE void body(int t, int n_tile, int m_tile) const {
        const int tm = t >> 1, tn = t & 1;
        const int rg = t >> 2, gq = t & 3;
        const int S = K >> 7;   // 128-k steps
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w);
        const int m_start = m_tile * 512 + tm * 32;

        // ---- tables -------------------------------------------------------------------------------
        {
            simd<uint32_t, 8> gi;
#pragma unroll
            for (int j = 0; j < 8; ++j) gi[j] = GRID[(t * 8 + j) & 255];
            slm_block_store<uint32_t, 8>(SLM_GRID + (uint32_t)t * 32u, gi);
            simd<uint32_t, 4> ev(0, 1);
            ev += (uint32_t)(t * 4);
            simd<uint32_t, 4> sg = ev | ((cbit(ev) & 1u) << 7);
            simd<uint32_t, 4> E = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m)
                E |= (((sg >> (2 * m)) & 1u) << (12 + m)) | (((sg >> (2 * m + 1)) & 1u) << (28 + m));
            slm_block_store<uint32_t, 4>(SLM_SIGN + (uint32_t)t * 16u, E);
        }
        nb_arrive();
        nb_wait();

        simd<uint32_t, 16> lane(0, 1);
        const uint32_t n0 = (uint32_t)(n_tile * 128 + rg * 16);
        simd<uint32_t, 16> rowoff = (lane + n0) * rowbytes;
        const uint32_t wr_base = (uint32_t)(rg * 4096 + gq * 1024);

        // ---- prologue: decode steps 0 and 1 (both halves of block 0) into ring buffers 0 and 1 ----
        const int NB = K >> 8;
        Raw rb;
        {
            const int b0 = S >> 24;   // 0 at run time; keeps the prologue decode generic
            rb = load_block(w32, rowoff, b0, gq);
            Prep p0 = prep(rb, b0, 0);
            Prep p1 = prep(rb, b0, 1);
#pragma unroll
            for (int l = 0; l < 4; ++l) dec_store(p0, dec_gather(p0, l), l, wr_base);
#pragma unroll
            for (int l = 0; l < 4; ++l) dec_store(p1, dec_gather(p1, l), l, BUFB + wr_base);
            rb = load_block(w32, rowoff, 1, gq);   // K >= 512 (entry guard): block 1 exists
        }

        simd<float, 128> acc[4][4];
        simd<uint16_t, 128> a_t[2][4];
        xesimd::config_2d_mem_access<uint16_t, 16, 8, 1> payA[4] = {mkpay(xb, K, M, m_start + 0), mkpay(xb, K, M, m_start + 8),
                                                                      mkpay(xb, K, M, m_start + 16), mkpay(xb, K, M, m_start + 24)};
        if constexpr (ACT) {
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int n = 0; n < 4; ++n) acc[m][n] = 0.f;
#pragma unroll
            for (int m = 0; m < 4; ++m)
                a_t[0][m] = xesimd::lsc_load_2d<uint16_t, 16, 8, 1, false, false, xesimd::cache_hint::cached,
                                                xesimd::cache_hint::cached>(payA[m]);
        }
        nb_arrive();
        nb_wait();      // full sync: tables + prologue decode visible
        nb_arrive();    // pairs with the wait of step 0

        // Step s (block s/2, half s%2) reads ring buffer s%3 and decodes step s+2 into buffer (s+2)%3; steps 2b and
        // 2b+1 decode the two halves of block b+1.
        uint32_t rdr = 0;
        uint32_t wrr = 2 * BUFB;
        for (int b = 0; b < NB; ++b) {
            const int bn = (b + 1 < NB) ? b + 1 : NB - 1;
            const int bnn = (b + 2 < NB) ? b + 2 : NB - 1;
#pragma unroll
            for (int hs = 0; hs < 2; ++hs) {
                Prep pp = prep(rb, bn, hs);
                if (hs == 1) rb = load_block(w32, rowoff, bnn, gq);
                const uint32_t rdb = rdr;
                const uint32_t wrb = wrr + wr_base;
                const int kstep = (b * 2 + hs) * 128;
                DG gs[4];
#pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    if ((sub & 1) == 0) gs[sub >> 1] = dec_gather(pp, sub >> 1);
                    if constexpr (ACT) {
                        // next 16-k tile (clamped at the end: reloads the last tile, harmless)
                        int kn = kstep + (sub + 1) * 16;
                        kn = (kn < K) ? kn : (K - 16);
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            payA[m].set_x((uint32_t)kn);
                            a_t[(sub + 1) & 1][m] = xesimd::lsc_load_2d<uint16_t, 16, 8, 1, false, false,
                                                                        xesimd::cache_hint::cached,
                                                                        xesimd::cache_hint::cached>(payA[m]);
                        }
                        simd<bf16, 256> bt[4];
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            simd<uint32_t, 128> bu =
                                slm_block_load<uint32_t, 128>(rdb + (uint32_t)((tn * 4 + n) * 4096 + sub * 512));
                            bt[n] = bu.template bit_cast_view<bf16>();
                        }
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            simd<bf16, 128> at = a_t[sub & 1][m].template bit_cast_view<bf16>();
#pragma unroll
                            for (int n = 0; n < 4; ++n)
                                acc[m][n] = xmx_ns::dpas<8, 8, float, float, bf16, bf16>(acc[m][n], bt[n], at);
                        }
                    }
                    if (sub & 1) {
                        if (sub == 1) nb_wait();   // all threads finished step s-1 (decode stores, reads of buffer (s-1)%3)
                        if (sub == 1) {
                            dec_store(pp, gs[0], 0, wrb);
                        } else {
                            dec_store(pp, gs[sub >> 1], sub >> 1, wrb);
                        }
                    }
                }
                nb_arrive();
                rdr = (rdr + BUFB == 3 * BUFB) ? 0u : rdr + BUFB;
                wrr = (wrr + BUFB == 3 * BUFB) ? 0u : wrr + BUFB;
            }
        }
        nb_wait();   // pairs with the last arrive

        if constexpr (ACT) {
            const uint32_t sw = (uint32_t)N * 4u - 1u;
            const uint32_t n_start = (uint32_t)(n_tile * 128 + tn * 64);
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int n = 0; n < 4; ++n)
                    xesimd::lsc_store_2d<float, 16, 8, xesimd::cache_hint::write_back,
                                         xesimd::cache_hint::write_back>(
                        y, sw, (uint32_t)M - 1u, sw, n_start + (uint32_t)(n * 16), (uint32_t)(m_start + m * 8),
                        acc[m][n]);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM_TOTAL>();
        __esimd_nbarrier_init(1);
        const int t = (int)it.get_local_id(0);
        const int wg = (int)it.get_group(0);
        const int mt = (M + 511) >> 9;
        const int n_tile = wg / mt, m_tile = wg % mt;
        const int tm = t >> 1;
        const int m_start = m_tile * 512 + tm * 32;
        if (m_start < M) body<true>(t, n_tile, m_tile);
        else body<false>(t, n_tile, m_tile);
    }
};

struct CastKernel {
    const float* x;
    uint16_t* y;
    void operator()(sycl::item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t base = (size_t)it.get_id(0) * 512;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            simd<float, 128> v = block_load<float, 128>(x + base + q * 128);
            simd<bf16, 128> b = v;
            simd<uint16_t, 128> u = b.template bit_cast_view<uint16_t>();
            block_store<uint16_t, 128>(y + base + q * 128, u);
        }
    }
};

// Process-wide bf16 x scratch (SLICE_M x MAX_K), allocated once on the first served call and bound to that
// call's queue; a call on another queue declines (rc 1) rather than share the buffer across queues.
std::mutex g_mu;
uint16_t* g_xb = nullptr;
sycl::queue* g_xb_queue = nullptr;

static bool aligned(const void* p, uintptr_t a) { return ((uintptr_t)p & (a - 1)) == 0; }

static bool served_shape(int N, int K) {
    return (N == 19968 && K == 6656) || (N == 6656 && K == 19968) || (N == 4096 && K == 6656) ||
           (N == 6656 && K == 4096);
}

static int run(int dtype, const void* packed, const float* x, void* out, int M, int N, int K, int grain) {
    // ---- guards: 1 = not served, nothing launched, nothing written
    if (dtype != 18 || grain != 256 || M < 2) return 1;
    if (!packed || !x || !out) return 1;
    if (!served_shape(N, K)) return 1;   // implies N % 128 == 0, K % 512 == 0, K >= 512, K <= MAX_K
    if (!aligned(packed, 4) || !aligned(x, 64) || !aligned(out, 64)) return 1;
    void* qp = laiath_get_active_queue_ptr();
    if (!qp) return 1;
    sycl::queue& q = *reinterpret_cast<sycl::queue*>(qp);
    try {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!g_xb) {
            uint16_t* p = sycl::malloc_device<uint16_t>((size_t)SLICE_M * MAX_K, q);
            if (!p) return 1;
            g_xb = p;
            g_xb_queue = &q;
        }
        if (g_xb_queue != &q) return 1;
        const uint8_t* w = static_cast<const uint8_t*>(packed);
        float* y = static_cast<float*>(out);
        const int nt = N / 128;
        const uint32_t rowbytes = (uint32_t)(K / 256) * 98u;
        sexp::properties props{iexp::grf_size<256>};
        for (int m0 = 0; m0 < M; m0 += SLICE_M) {
            const int ms = (M - m0 < SLICE_M) ? (M - m0) : SLICE_M;
            const float* xs = x + (size_t)m0 * K;
            float* ys = y + (size_t)m0 * N;
            uint16_t* xb = g_xb;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::range<1>((size_t)ms * K / 512), CastKernel{xs, xb});
            });
            GemmKernel k{w, xb, ys, ms, N, K, rowbytes};
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>((size_t)nt * 32, 32), props, k);
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_prefill_iq3xxs_gemm error: %s\n", e.what());
        return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_prefill_iq3xxs_gemm error: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] muse_glimmer_prefill_iq3xxs_gemm unknown foreign exception\n");
        return -3;
    }
}

}  // namespace mgpg

// Production entry (muse_glimmer/layer.rs proj() calls it first for dtype 18 at seq_q > 1). Returns 0 when launched,
// 1 for an unserved argument set (nothing launched or written), -1..-3 for a SYCL / std / foreign exception.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in(
    int dtype, const void* packed, const float* input_f32, void* output_f32,
    int M, int N, int K, int grain)
{
    return mgpg::run(dtype, packed, input_f32, output_f32, M, N, K, grain);
}
