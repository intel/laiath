// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer IQ3_XXS m-row verify GEMVs, LGRF DLL (grf_size<256> is honoured here; the main DLL compiles the same
// kernels to 128 GRF with spill). New symbols (LGRF DLL):
//   laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf  (two 4096 x 6656 weights: attn q, attn output gate)
//   laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf (two 19968 x 6656 weights: ffn gate, ffn up)
//   laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf    (6656 x 4096)
//   laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf    (6656 x 19968)
// Same argument list, layout, guards and results as the main-DLL entries of the same name without _lgrf
// (esimd_muse_glimmer_verify_iq3xxs.cpp): input f32 [m, ncols] row-major, outputs f32 [m, nrows] row-major (one per
// weight), m 1..16. rc 0 ok; -1 declined before any launch (other shape, m outside 1..16, a null pointer or a pointer
// not 4-byte aligned; outputs untouched); -2..-4 on an exception. When every output is 16-byte aligned the entry runs
// mg_vfy_xs::Kernel (pairs) or mg_vfy_xs::KernelS (attn out, ffn down) below; otherwise it calls the main-DLL entry
// (mg_vfy::Kernel), which gives the same bits.
//
// Existing entries considered: the main-DLL entries above (kept as the unaligned-output fallback of this file). The
// mg_vfy helpers (grid table, block decode, load ring) are copied verbatim from esimd_muse_glimmer_verify_iq3xxs.cpp
// into namespace mg_vfy_l because the LGRF DLL is a separate device image; that file is not edited.
//
// mg_vfy_xs::Kernel (two weights): work split as mg_vfy::Kernel (KT = 13 threads per work-group, thread t owns block
// pair t of every row of the work-group's RPW rows), but the m input rows are walked in tiles of MT <= MTB rows: per
// tile every thread loads and SoA-permutes its 512-float x slice of the MT rows once and keeps it in GRF, then streams
// the RPW weight rows over it (decode once per weight row, then per input row r the unchanged per-lane sequence
// W0 . x0 .. W3 . x3, acc += t * db64, block 2t then 2t + 1). The 64 -> 1 lane reduce is esimd reduce<float> (2 and 4
// row tiles, the 4096-row pair) or the same halving tree run for RC weight rows side by side (1 and 3 row tiles of the
// 19968-row pair; reduce_tail). The KT per-thread partials of each (row, r) go to SLM (double buffered by tile parity)
// and are combined p_0 + p_1 + ... + p_12 left to right, 8 weight rows per vector. Launched with grf_size<256>: the x
// tile takes 96-128 GRF at MT 3-4.
// mg_vfy_xs::KernelS (one weight): the same tiles and per-row helpers; the KT block pairs of a row may be shared by
// fewer threads (each thread walks its block pairs one after the other), and the combine is SEQ (attn out, as above)
// or TREE (the masked 64-lane halving tree of mg_vfy::Kernel TREE).
// mg_vfy_xs::KernelD (ffn down): the 39 block pairs of a row on 8 threads as in KernelS, with levels 1..3 of the TREE
// combine summed in registers by the thread that owns their operands (one partial per thread and (row, r) in SLM, so a
// work-group can hold 32 weight rows), a weight-row load ring that runs on across block pairs and tiles (Seg), and an
// L1 / L2 prefetch of the row 4 ahead (3-row kernel).
//
// NUMERICS: each output element comes from the same operation sequence as mg_vfy::Kernel (SEQ for the pairs and attn
// out, TREE for ffn down), so row r is bit-identical to the AR decode entry on input row r (q + gate:
// laiath_muse_glimmer_iq3xxs_decode_m1_pair; ffn gate + up: laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up; attn
// out: laiath_muse_glimmer_iq3xxs_decode_m1_attn_out; ffn down: laiath_dequant_matvec_iq3_xxs), independent of m, of
// the tile it falls in, of the thread count and of the other rows; no atomics (byte-identical reruns). Built with the
// deterministic fp flags of build.rs (compile_objects_parallel applies them to the LGRF TUs too).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);
// Main-DLL entries (mg_vfy::Kernel): the fallback when an output is not 16-byte aligned.
extern "C" __declspec(dllimport) int laiath_muse_glimmer_verify_iq3xxs_qgate_pair(
    const void* weight0, const void* weight1, const float* input, float* output0, float* output1, int m, int nrows,
    int ncols);
extern "C" __declspec(dllimport) int laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(
    const void* weight0, const void* weight1, const float* input, float* output0, float* output1, int m, int nrows,
    int ncols);
extern "C" __declspec(dllimport) int laiath_muse_glimmer_verify_iq3xxs_attn_out(
    const void* weight, const float* input, float* output, int m, int nrows, int ncols);
extern "C" __declspec(dllimport) int laiath_muse_glimmer_verify_iq3xxs_ffn_down(
    const void* weight, const float* input, float* output, int m, int nrows, int ncols);

using namespace sycl::ext::intel::esimd;

static sycl::queue& mg_vfy_lgrf_queue() {
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[LAIATH-LGRF-MGVFY] FATAL: main DLL active queue is null (laiath_gpu_init not called)\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

// Helpers copied verbatim from namespace mg_vfy of esimd_muse_glimmer_verify_iq3xxs.cpp (grid, decode, load ring).
namespace mg_vfy_l {
// IQ3_XXS grid, verbatim copy of mg_iq3xxs_dec::GRID in esimd_dequant_matvec.cpp (ggml iq3xxs_grid).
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

constexpr uint32_t SLM_GRID = 0;      // f32 grid: 256 entries x 4 floats
constexpr uint32_t SLM_PART = 4096;   // partials (row, r, t) start after the grid
constexpr int MMAX = 16;              // largest m (row slots per weight row in SLM)

// Expands grid quarter C (entries 64 C .. 64 C + 63) into SLM as 4 floats per entry.
template <int C>
ESIMD_INLINE void fill_grid() {
    simd<uint32_t, 64> g;
#pragma unroll
    for (int j = 0; j < 64; ++j) g[j] = GRID[C * 64 + j];
    simd<float, 256> o;
#pragma unroll
    for (int k = 0; k < 4; ++k) o.template select<64, 4>(k) = convert<float>((g >> (8 * k)) & 0xffu);
#pragma unroll
    for (int q = 0; q < 4; ++q)
        slm_block_store<float, 64>(SLM_GRID + C * 1024 + q * 256, o.template select<64, 1>(64 * q));
}

struct Consts {
    simd<uint32_t, 64> hs;   // 28 - 4 * (lane & 1): moves nibble h of the sign byte to bits 28..31
    simd<uint32_t, 32> sh;   // 7 * (j & 3): shift of the j-th 7-bit sign index in its aux word
};

// Decodes one 98 B block (D = dword view of the loaded data, OB = u16 index of d inside D) into the signed grid values
// W (SoA: W[k][lane] = weight 4 * lane + k of the block, before the sub-block scale) and the per-lane scale db64.
// Same operations as mg_iq3xxs_dec::blk up to the product.
template <int OB>
ESIMD_INLINE void decode(simd<uint32_t, 32>& D, simd<float, 256>& W, simd<float, 64>& db64, const Consts& c) {
    simd<uint16_t, 64> S = D.template bit_cast_view<uint16_t>();
    simd<uint8_t, 64> qb = S.template select<32, 1>(OB + 1).template bit_cast_view<uint8_t>();
    simd<uint32_t, 64> goff = convert<uint32_t>(qb);

    simd<uint16_t, 8> aeh = S.template select<8, 2>(OB + 33);
    simd<uint16_t, 8> aoh = S.template select<8, 2>(OB + 34);
    simd<uint32_t, 8> aux = convert<uint32_t>(aeh) | (convert<uint32_t>(aoh) << 16);

    simd<sycl::half, 64> Sh = D.template bit_cast_view<sycl::half>();
    simd<sycl::half, 1> dh = Sh.template select<1, 1>(OB);
    simd<float, 8> dd = convert<float>(dh).template replicate_w<8, 1>(0);
    simd<float, 8> dbv = (convert<float>(aux >> 28) + 0.5f) * dd * 0.5f;
    db64 = dbv.template replicate_vs_w_hs<8, 1, 8, 0>(0);

    simd<uint32_t, 32> aux32 = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    simd<uint32_t, 32> s7 = (aux32 >> c.sh) & 127u;
    simd<uint32_t, 32> sg = s7 | ((cbit(s7) & 1u) << 7);
    simd<uint32_t, 64> u = sg.template replicate_vs_w_hs<32, 1, 2, 0>(0) << c.hs;

    goff <<= 4;
    simd<float, 256> G = slm_gather<float, 256, 4>(goff);  // SoA: G[k][lane] = grid byte k of weight group lane
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        simd<uint32_t, 64> m = (u << (3 - k)) & 0x80000000u;
        simd<uint32_t, 64> gk = G.template select<64, 1>(64 * k).template bit_cast_view<uint32_t>();
        simd<uint32_t, 64> wi = gk ^ m;
        W.template select<64, 1>(64 * k) = wi.template bit_cast_view<float>();
    }
}


struct Slot {
    simd<uint32_t, 32> a;
    simd<uint32_t, 32> b;
};

ESIMD_INLINE void issue(Slot& s, const uint8_t* p8) {
    const uint32_t* p = (const uint32_t*)p8;
    s.a = block_load<uint32_t, 32>(p);        // bytes [0, 128) of the block pair
    s.b = block_load<uint32_t, 32>(p + 17);   // bytes [68, 196): ends at the end of the pair
}


inline bool aligned4(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0; }
inline bool m_ok(int m) { return m >= 1 && m <= MMAX; }
}  // namespace mg_vfy_l

namespace mg_vfy_xs {
using mg_vfy_l::Consts;
using mg_vfy_l::Slot;
using mg_vfy_l::decode;
using mg_vfy_l::issue;
using mg_vfy_l::SLM_PART;

namespace sexp = sycl::ext::oneapi::experimental;
namespace iexp = sycl::ext::intel::experimental;

constexpr int RC1 = 4;   // weight rows per batched-reduce chunk, 1-row tiles
constexpr int RC3 = 4;   // weight rows per batched-reduce chunk, 3-row tiles

// Levels 32 -> 16 -> 8 -> 4 -> 2 -> 1 of NV independent 64-lane reduce trees, all NV trees side by side. H1 holds the
// NV vectors after the first level (lane i + lane i + 32); every level adds lane i and lane i + N/2 of each vector,
// exactly the halving of esimd::reduce<float>(simd<float, 64>, std::plus).
template <int NV>
ESIMD_INLINE simd<float, NV> reduce_tail(const simd<float, NV * 32>& H1) {
    simd<float, NV * 32> h1 = H1;
    auto v1 = h1.template bit_cast_view<float, NV, 32>();
    simd<float, NV * 16> a1 = v1.template select<NV, 1, 16, 1>(0, 0).read();
    simd<float, NV * 16> b1 = v1.template select<NV, 1, 16, 1>(0, 16).read();
    simd<float, NV * 16> h2 = a1 + b1;
    auto v2 = h2.template bit_cast_view<float, NV, 16>();
    simd<float, NV * 8> a2 = v2.template select<NV, 1, 8, 1>(0, 0).read();
    simd<float, NV * 8> b2 = v2.template select<NV, 1, 8, 1>(0, 8).read();
    simd<float, NV * 8> h3 = a2 + b2;
    auto v3 = h3.template bit_cast_view<float, NV, 8>();
    simd<float, NV * 4> a3 = v3.template select<NV, 1, 4, 1>(0, 0).read();
    simd<float, NV * 4> b3 = v3.template select<NV, 1, 4, 1>(0, 4).read();
    simd<float, NV * 4> h4 = a3 + b3;
    auto v4 = h4.template bit_cast_view<float, NV, 4>();
    simd<float, NV * 2> a4 = v4.template select<NV, 1, 2, 1>(0, 0).read();
    simd<float, NV * 2> b4 = v4.template select<NV, 1, 2, 1>(0, 2).read();
    simd<float, NV * 2> h5 = a4 + b4;
    auto v5 = h5.template bit_cast_view<float, NV, 2>();
    simd<float, NV> a5 = v5.template select<NV, 1, 1, 1>(0, 0).read();
    simd<float, NV> b5 = v5.template select<NV, 1, 1, 1>(0, 1).read();
    return a5 + b5;
}

// KT block-pair threads per row, RPW rows per work-group, NR rows per weight, MTB largest input-row tile.
template <int KT, int RPW, int NR, int MTB>
struct Kernel {
    static constexpr int NC = KT * 512;
    // batched reduce levels pay off for 1 and 3 input rows on the wide pair; 2 and 4 rows and the 4096-row pair keep
    // one reduce per (row, r)
    static constexpr bool BATCH_MT(int mt) { return NR > 4096 && (mt == 1 || mt == 3); }
    static constexpr size_t ROWB = (size_t)KT * 196;
    static constexpr int NW = NR / RPW;
    static constexpr uint32_t PARTSZ = (uint32_t)(KT * MTB * RPW) * 4u;   // one partial buffer
    static constexpr uint32_t SLM_TOTAL = SLM_PART + 2 * PARTSZ;
    static_assert(KT >= 4, "threads 0..3 fill the four grid quarters");
    static_assert(MTB == 3 || MTB == 4, "tile ladder: 3-row kernel for m <= 3, 4-row kernel above");
    static_assert(RPW >= 8 && RPW % 8 == 0, "vector combine works on 8 weight rows");
    static_assert(RC1 % 2 == 0 && RC3 % 2 == 0 && RPW % RC1 == 0 && RPW % RC3 == 0, "chunk of whole slot pairs");
    static_assert(NR % RPW == 0, "no row tail");
    static_assert(SLM_TOTAL <= 65536, "SLM budget");

    const uint8_t* w0;
    const uint8_t* w1;
    const float* x;
    float* y0;
    float* y1;
    int m;

    // acc += (sum over k of W[k] * x[k], k ascending) * db64; operands in named temporaries as in mg_vfy_l::dot
    template <int XN>
    static ESIMD_INLINE void dot1(simd<float, 64>& acc, simd<float, 256>& W, simd<float, 64>& db64,
                                  simd<float, XN>& X, int xo) {
        simd<float, 64> t;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            simd<float, 64> wk = W.template select<64, 1>(64 * k);
            simd<float, 64> xk = X.template select<64, 1>(xo + 64 * k);
            if (k == 0) t = wk * xk;
            else t += wk * xk;
        }
        acc += t * db64;
    }

    // One weight row (block pair in s) against the MT rows held in X; leaves the first reduce level (64 -> 32 lanes)
    // of each (row, r) in H1 slot r * RC + c, the remaining levels run per chunk in reduce_tail.
    template <int MT, int RC>
    static ESIMD_INLINE void row(Slot& s, int c, simd<float, MT * 512>& X, simd<float, MT * RC * 32>& H1,
                                 const Consts& cs) {
        simd<float, 256> W0, W1;
        simd<float, 64> d0, d1;
        decode<0>(s.a, W0, d0, cs);
        decode<15>(s.b, W1, d1, cs);
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            simd<float, 64> acc = 0.f;
            dot1(acc, W0, d0, X, r * 512);
            dot1(acc, W1, d1, X, r * 512 + 256);
            H1.template select<32, 1>((r * RC + c) * 32) =
                acc.template select<32, 1>(0) + acc.template select<32, 1>(32);
        }
    }

    // One reduce<float> per (row, r), stored straight into PV.
    template <int MT>
    static ESIMD_INLINE void row_n(Slot& s, int j, simd<float, MT * 512>& X, simd<float, MT * RPW>& PV,
                                   const Consts& cs) {
        simd<float, 256> W0, W1;
        simd<float, 64> d0, d1;
        decode<0>(s.a, W0, d0, cs);
        decode<15>(s.b, W1, d1, cs);
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            simd<float, 64> acc = 0.f;
            dot1(acc, W0, d0, X, r * 512);
            dot1(acc, W1, d1, X, r * 512 + 256);
            PV[r * RPW + j] = reduce<float>(acc, std::plus<>());
        }
    }

    // Input rows r0 .. r0 + MT - 1 against the work-group's RPW weight rows; partials in SLM buffer par.
    template <int MT>
    static ESIMD_INLINE void tile(int r0, int par, bool more, Slot& sA, Slot& sB, const uint8_t* wp, const float* xt,
                                  float* y, uint32_t wgrow0, int t, const Consts& cs) {
        simd<float, MT * 512> X;
#pragma unroll
        for (int r = 0; r < MT; ++r) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float* xp = xt + (size_t)(r0 + r) * NC + b * 256;
                simd<float, 256> xb;
#pragma unroll
                for (int q = 0; q < 4; ++q) xb.template select<64, 1>(64 * q) = block_load<float, 64>(xp + 64 * q);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    X.template select<64, 1>(r * 512 + b * 256 + k * 64) = xb.template select<64, 4>(k);
            }
        }
        simd<float, MT * RPW> PV;
        if constexpr (BATCH_MT(MT)) {
            constexpr int RC = MT == 1 ? RC1 : RC3;   // weight rows per batched-reduce chunk
            for (int j = 0; j < RPW; j += RC) {
                simd<float, MT * RC * 32> H1;
#pragma unroll
                for (int c = 0; c < RC; ++c) {
                    const int i = j + c;
                    if ((c & 1) == 0) {
                        issue(sB, wp + (size_t)(i + 1) * ROWB);
                        row<MT, RC>(sA, c, X, H1, cs);
                    } else {
                        if (i + 1 < RPW) issue(sA, wp + (size_t)(i + 1) * ROWB);
                        row<MT, RC>(sB, c, X, H1, cs);
                    }
                }
                simd<float, MT * RC> R = reduce_tail<MT * RC>(H1);
#pragma unroll
                for (int r = 0; r < MT; ++r) PV.template select<RC, 1>(r * RPW + j) = R.template select<RC, 1>(r * RC);
            }
        } else {
            for (int j = 0; j < RPW; j += 2) {
                issue(sB, wp + (size_t)(j + 1) * ROWB);
                row_n<MT>(sA, j, X, PV, cs);
                if (j + 2 < RPW) issue(sA, wp + (size_t)(j + 2) * ROWB);
                row_n<MT>(sB, j + 1, X, PV, cs);
            }
        }
        if (more) issue(sA, wp);   // next tile's first weight row

        const uint32_t pbase = SLM_PART + (uint32_t)par * PARTSZ;
#pragma unroll
        for (int r = 0; r < MT; ++r)
            slm_block_store<float, RPW>(pbase + (uint32_t)((t * MTB + r) * RPW) * 4u,
                                        PV.template select<RPW, 1>(r * RPW));
        fence<memory_kind::local>();
        barrier();
        constexpr int CH = RPW / 8;
        for (int i = t; i < MT * CH; i += KT) {
            const int r = i / CH;
            const int jc = (i - r * CH) * 8;
            simd<float, 8> s = slm_block_load<float, 8>(pbase + (uint32_t)((0 * MTB + r) * RPW + jc) * 4u);
#pragma unroll
            for (int tt = 1; tt < KT; ++tt)
                s += slm_block_load<float, 8>(pbase + (uint32_t)((tt * MTB + r) * RPW + jc) * 4u);
            block_store<float, 8>(y + (size_t)(r0 + r) * NR + wgrow0 + (uint32_t)jc, s);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM_TOTAL>();
        const int t = (int)it.get_local_id(0);
        const int g = (int)it.get_group(0);
        const bool second = g >= NW;                       // uniform per work-group
        const uint8_t* w = second ? w1 : w0;
        float* y = second ? y1 : y0;
        const uint32_t wgrow0 = (uint32_t)(second ? g - NW : g) * RPW;
        const uint8_t* wp = w + (size_t)wgrow0 * ROWB + (size_t)t * 196;
        const float* xt = x + (size_t)t * 512;

        Slot sA, sB;
        issue(sA, wp);  // first DRAM loads do not wait for the table
        switch (t) {
            case 0: mg_vfy_l::fill_grid<0>(); break;
            case 1: mg_vfy_l::fill_grid<1>(); break;
            case 2: mg_vfy_l::fill_grid<2>(); break;
            case 3: mg_vfy_l::fill_grid<3>(); break;
            default: break;
        }
        Consts cs;
        {
            simd<uint32_t, 64> e(0, 1);
            cs.hs = 28 - 4 * (e & 1);
            simd<uint32_t, 32> j(0, 1);
            cs.sh = (j & 3) * 7;
        }
        barrier();  // grid table visible

        // Tile ladder: MTB-row tiles, then the remainder as one 3-, 2- or 1-row tile.
        int r0 = 0, par = 0;
        while (r0 < m) {
            const int rem = m - r0;
            if (rem >= MTB) {
                tile<MTB>(r0, par, rem > MTB, sA, sB, wp, xt, y, wgrow0, t, cs);
                r0 += MTB;
            } else if (rem == 2) {
                tile<2>(r0, par, false, sA, sB, wp, xt, y, wgrow0, t, cs);
                r0 += 2;
            } else {
                // rem is 1, or 3 in the 4-row kernel only: with MTB == 3 a 3-row remainder takes the branch above, so the
                // 3-row tile exists only in the MTB >= 4 instantiation (no constant-false rem == 3 test for MTB == 3)
                if constexpr (MTB >= 4) {
                    if (rem == 3) {
                        tile<3>(r0, par, false, sA, sB, wp, xt, y, wgrow0, t, cs);
                        r0 += 3;
                    } else {
                        tile<1>(r0, par, false, sA, sB, wp, xt, y, wgrow0, t, cs);
                        r0 += 1;
                    }
                } else {
                    tile<1>(r0, par, false, sA, sB, wp, xt, y, wgrow0, t, cs);
                    r0 += 1;
                }
            }
            par ^= 1;
        }
    }
};

template <int KT, int RPW, int NR, int MTB>
inline void launch(sycl::queue& q, const void* w0, const void* w1, const float* x, float* y0, float* y1, int m) {
    using K = Kernel<KT, RPW, NR, MTB>;
    const size_t nwg = (size_t)K::NW * 2;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * KT, KT), sexp::properties{iexp::grf_size<256>},
                       K{(const uint8_t*)w0, (const uint8_t*)w1, x, y0, y1, m});
    });
}

// The combine stores 8 floats per block_store: both outputs must be 16-byte aligned (row offsets NR * 4 and
// (wgrow0 + jc) * 4 are multiples of 32 B). The entries fall back to the main-DLL entry (mg_vfy::Kernel) otherwise.
inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// One weight, the x-stationary tiles of Kernel. The KT block pairs of a row are shared by KTH threads: thread t owns
// block pairs t, t + KTH, t + 2 KTH, ... (< KT) and walks them one after the other, each with its own x tile load and
// its RPW weight rows, so a weight row is still decoded once per block pair and every per-thread partial is the one of
// the KT-thread work split. The partials go to SLM slot (pair, r, row) and the combine order is selected by TREE:
//   SEQ:  p_0 + p_1 + ... + p_{KT-1} left to right (Kernel, mg_vfy::Kernel SEQ);
//   TREE: the 64-lane halving tree of reduce<float> with lanes >= KT zero (mg_vfy::Kernel TREE): level 1 adds lane l
//         and lane l + 32 (zero when l + 32 >= KT), then 16, 8, 4, 2, 1, 8 weight rows side by side.
template <int KT, int KTH, int RPW, int NR, int MTB, bool TREE>
struct KernelS {
    using KB = Kernel<KT, RPW, NR, MTB>;   // per-row helpers (dot1, row, row_n) and the batched-reduce rule
    static constexpr int NC = KT * 512;
    static constexpr int NP = (KT + KTH - 1) / KTH;   // block pairs per thread (passes)
    static constexpr size_t ROWB = (size_t)KT * 196;
    static constexpr int NW = NR / RPW;
    static constexpr uint32_t PARTSZ = (uint32_t)(KT * MTB * RPW) * 4u;   // one partial buffer
    static constexpr uint32_t SLM_TOTAL = SLM_PART + 2 * PARTSZ;
    static_assert(KTH >= 4 && KTH <= KT, "threads 0..3 fill the four grid quarters; no thread without a block pair");
    static_assert(!TREE || KT <= 64, "TREE combines at most 64 partials");
    static_assert(NR % RPW == 0 && RPW % 8 == 0, "no row tail, 8-row combine vectors");
    static_assert(SLM_TOTAL <= 65536, "SLM budget");

    const uint8_t* w;
    const float* x;
    float* y;
    int m;

    // Partial of block pair v, input row r, weight row j: SLM float index (v * MTB + r) * RPW + j of buffer par.
    template <int MT>
    static ESIMD_INLINE void tile(int r0, int par, bool more, Slot& sA, Slot& sB, const uint8_t* wp, const float* xt,
                                  float* y, uint32_t wgrow0, int t, const Consts& cs) {
        const uint32_t pbase = SLM_PART + (uint32_t)par * PARTSZ;
        for (int p = 0; p < NP; ++p) {
            const int v = t + p * KTH;
            if (v >= KT) break;
            const uint8_t* wv = wp + (size_t)(p * KTH) * 196;   // sA holds row 0 of this pass
            const float* xv = xt + (size_t)(p * KTH) * 512;
            simd<float, MT * 512> X;
#pragma unroll
            for (int r = 0; r < MT; ++r) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const float* xp = xv + (size_t)(r0 + r) * NC + b * 256;
                    simd<float, 256> xb;
#pragma unroll
                    for (int q = 0; q < 4; ++q) xb.template select<64, 1>(64 * q) = block_load<float, 64>(xp + 64 * q);
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        X.template select<64, 1>(r * 512 + b * 256 + k * 64) = xb.template select<64, 4>(k);
                }
            }
            simd<float, MT * RPW> PV;
            if constexpr (KB::BATCH_MT(MT)) {
                constexpr int RC = MT == 1 ? RC1 : RC3;
                for (int j = 0; j < RPW; j += RC) {
                    simd<float, MT * RC * 32> H1;
#pragma unroll
                    for (int c = 0; c < RC; ++c) {
                        const int i = j + c;
                        if ((c & 1) == 0) {
                            issue(sB, wv + (size_t)(i + 1) * ROWB);
                            KB::template row<MT, RC>(sA, c, X, H1, cs);
                        } else {
                            if (i + 1 < RPW) issue(sA, wv + (size_t)(i + 1) * ROWB);
                            KB::template row<MT, RC>(sB, c, X, H1, cs);
                        }
                    }
                    simd<float, MT * RC> R = reduce_tail<MT * RC>(H1);
#pragma unroll
                    for (int r = 0; r < MT; ++r)
                        PV.template select<RC, 1>(r * RPW + j) = R.template select<RC, 1>(r * RC);
                }
            } else {
                for (int j = 0; j < RPW; j += 2) {
                    issue(sB, wv + (size_t)(j + 1) * ROWB);
                    KB::template row_n<MT>(sA, j, X, PV, cs);
                    if (j + 2 < RPW) issue(sA, wv + (size_t)(j + 2) * ROWB);
                    KB::template row_n<MT>(sB, j + 1, X, PV, cs);
                }
            }
            if (v + KTH < KT) issue(sA, wv + (size_t)KTH * 196);   // next pass: row 0 of block pair v + KTH
            else if (more) issue(sA, wp);                          // next tile: row 0 of block pair t
#pragma unroll
            for (int r = 0; r < MT; ++r)
                slm_block_store<float, RPW>(pbase + (uint32_t)((v * MTB + r) * RPW) * 4u,
                                            PV.template select<RPW, 1>(r * RPW));
        }
        fence<memory_kind::local>();
        barrier();
        constexpr int CH = RPW / 8;
        for (int i = t; i < MT * CH; i += KTH) {
            const int r = i / CH;
            const int jc = (i - r * CH) * 8;
            const uint32_t o = pbase + (uint32_t)(r * RPW + jc) * 4u;   // + v * MTB * RPW * 4 for block pair v
            constexpr uint32_t VS = (uint32_t)(MTB * RPW) * 4u;
            simd<float, 8> s;
            if constexpr (TREE) {
                simd<float, 256> H;   // level 1: H[8 l + c] = lane l + lane l + 32 of weight row jc + c
#pragma unroll
                for (int l = 0; l < 32; ++l) {
                    simd<float, 8> a = 0.f;
                    simd<float, 8> b = 0.f;
                    if (l < KT) a = slm_block_load<float, 8>(o + (uint32_t)l * VS);
                    if (l + 32 < KT) b = slm_block_load<float, 8>(o + (uint32_t)(l + 32) * VS);
                    H.template select<8, 1>(8 * l) = a + b;
                }
                simd<float, 128> H2 = H.template select<128, 1>(0) + H.template select<128, 1>(128);
                simd<float, 64> H3 = H2.template select<64, 1>(0) + H2.template select<64, 1>(64);
                simd<float, 32> H4 = H3.template select<32, 1>(0) + H3.template select<32, 1>(32);
                simd<float, 16> H5 = H4.template select<16, 1>(0) + H4.template select<16, 1>(16);
                s = H5.template select<8, 1>(0) + H5.template select<8, 1>(8);
            } else {
                s = slm_block_load<float, 8>(o);
#pragma unroll
                for (int tt = 1; tt < KT; ++tt) s += slm_block_load<float, 8>(o + (uint32_t)tt * VS);
            }
            block_store<float, 8>(y + (size_t)(r0 + r) * NR + wgrow0 + (uint32_t)jc, s);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM_TOTAL>();
        const int t = (int)it.get_local_id(0);
        const uint32_t wgrow0 = (uint32_t)it.get_group(0) * RPW;
        const uint8_t* wp = w + (size_t)wgrow0 * ROWB + (size_t)t * 196;
        const float* xt = x + (size_t)t * 512;

        Slot sA, sB;
        issue(sA, wp);
        switch (t) {
            case 0: mg_vfy_l::fill_grid<0>(); break;
            case 1: mg_vfy_l::fill_grid<1>(); break;
            case 2: mg_vfy_l::fill_grid<2>(); break;
            case 3: mg_vfy_l::fill_grid<3>(); break;
            default: break;
        }
        Consts cs;
        {
            simd<uint32_t, 64> e(0, 1);
            cs.hs = 28 - 4 * (e & 1);
            simd<uint32_t, 32> j(0, 1);
            cs.sh = (j & 3) * 7;
        }
        barrier();  // grid table visible

        // Tile ladder of Kernel: MTB-row tiles, then the remainder as one 3-, 2- or 1-row tile.
        int r0 = 0, par = 0;
        while (r0 < m) {
            const int rem = m - r0;
            if (rem >= MTB) {
                tile<MTB>(r0, par, rem > MTB, sA, sB, wp, xt, y, wgrow0, t, cs);
                r0 += MTB;
            } else if (rem == 2) {
                tile<2>(r0, par, false, sA, sB, wp, xt, y, wgrow0, t, cs);
                r0 += 2;
            } else {
                // rem is 1, or 3 in the 4-row kernel only: with MTB == 3 a 3-row remainder takes the branch above, so the
                // 3-row tile exists only in the MTB >= 4 instantiation (no constant-false rem == 3 test for MTB == 3)
                if constexpr (MTB >= 4) {
                    if (rem == 3) {
                        tile<3>(r0, par, false, sA, sB, wp, xt, y, wgrow0, t, cs);
                        r0 += 3;
                    } else {
                        tile<1>(r0, par, false, sA, sB, wp, xt, y, wgrow0, t, cs);
                        r0 += 1;
                    }
                } else {
                    tile<1>(r0, par, false, sA, sB, wp, xt, y, wgrow0, t, cs);
                    r0 += 1;
                }
            }
            par ^= 1;
        }
    }
};

template <int KT, int KTH, int RPW, int NR, int MTB, bool TREE>
inline void launch1(sycl::queue& q, const void* w, const float* x, float* y, int m) {
    using K = KernelS<KT, KTH, RPW, NR, MTB, TREE>;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)K::NW * KTH, KTH), sexp::properties{iexp::grf_size<256>},
                       K{(const uint8_t*)w, x, y, m});
    });
}

// Weight-row streaming over an x tile with a D-slot load ring that runs on across segments, for the one-weight kernels.
// A segment is the RPW weight rows of one block pair (row 0 at wv, row stride ROWB); the per-row arithmetic is
// Kernel::row / row_n (so every partial is the one of Kernel at the same tile). Before row i of a segment is decoded,
// row i + D - 1 is issued into ring slot (i + D - 1) % D and, with PF > 0, row i + PF is prefetched into L1 and L2;
// past the last row both run on into the first rows of the next segment (row 0 at wn) when hn is set, and stop
// otherwise. The slot of row i is i % D in every segment (RPW % D == 0), so a segment starts with its rows 0 .. D - 2
// in flight in slots 0 .. D - 2.
template <int KT, int RPW, int NR, int MTB, int D, int PF>
struct Seg {
    using KB = Kernel<KT, RPW, NR, MTB>;
    static constexpr int NC = KT * 512;
    static constexpr size_t ROWB = (size_t)KT * 196;
    static_assert(D == 2 || D == 4, "ring depth: 2 or 4 slots");
    static_assert(PF == 0 || PF >= D, "the prefetch runs ahead of the ring");
    static_assert(RPW % D == 0 && RC1 % D == 0 && RC3 % D == 0, "whole rings per segment and per batched-reduce chunk");

    // Input rows r0 .. r0 + MT - 1, columns [xt, xt + 512) of each, into X in the SoA order of the grid gather.
    template <int MT>
    static ESIMD_INLINE void load_x(simd<float, MT * 512>& X, const float* xt, int r0) {
#pragma unroll
        for (int r = 0; r < MT; ++r) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float* xp = xt + (size_t)(r0 + r) * NC + b * 256;
                simd<float, 256> xb;
#pragma unroll
                for (int q = 0; q < 4; ++q) xb.template select<64, 1>(64 * q) = block_load<float, 64>(xp + 64 * q);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    X.template select<64, 1>(r * 512 + b * 256 + k * 64) = xb.template select<64, 4>(k);
            }
        }
    }

    // Prefetch (L1 and L2 cached) of the bytes issue() loads for the block pair at p8.
    static ESIMD_INLINE void pf(const uint8_t* p8) {
        const uint32_t* p = (const uint32_t*)p8;
        prefetch<uint32_t, 32>(p, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
        prefetch<uint32_t, 32>(p + 17, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    }

    // Prefetch (k = i + PF) and ring issue (k = i + D - 1) before row i is decoded; k >= RPW is row k - RPW of the next
    // segment, touched only when hn.
    static ESIMD_INLINE void ahead(Slot& sl, int i, const uint8_t* wv, const uint8_t* wn, bool hn) {
        if constexpr (PF > 0) {
            const int kp = i + PF;
            if (kp < RPW) pf(wv + (size_t)kp * ROWB);
            else if (hn && kp < 2 * RPW) pf(wn + (size_t)(kp - RPW) * ROWB);
        }
        const int k = i + D - 1;
        if (k < RPW) issue(sl, wv + (size_t)k * ROWB);
        else if (hn) issue(sl, wn + (size_t)(k - RPW) * ROWB);
    }

    // One segment against the MT rows in X: one partial per (row, r) in PV (PV[r * RPW + j]).
    template <int MT>
    static ESIMD_INLINE void seg(Slot (&s)[D], const uint8_t* wv, const uint8_t* wn, bool hn, simd<float, MT * 512>& X,
                                 simd<float, MT * RPW>& PV, const Consts& cs) {
        if constexpr (KB::BATCH_MT(MT)) {
            constexpr int RC = MT == 1 ? RC1 : RC3;   // weight rows per batched-reduce chunk
            for (int j = 0; j < RPW; j += RC) {
                simd<float, MT * RC * 32> H1;
#pragma unroll
                for (int c = 0; c < RC; ++c) {
                    ahead(s[(c + D - 1) % D], j + c, wv, wn, hn);
                    KB::template row<MT, RC>(s[c % D], c, X, H1, cs);
                }
                simd<float, MT * RC> R = reduce_tail<MT * RC>(H1);
#pragma unroll
                for (int r = 0; r < MT; ++r) PV.template select<RC, 1>(r * RPW + j) = R.template select<RC, 1>(r * RC);
            }
        } else {
            for (int j = 0; j < RPW; j += D) {
#pragma unroll
                for (int c = 0; c < D; ++c) {
                    ahead(s[(c + D - 1) % D], j + c, wv, wn, hn);
                    KB::template row_n<MT>(s[c], j + c, X, PV, cs);
                }
            }
        }
    }
};

// ffn down (39 block pairs per row) on 8 threads with the first three levels of the TREE combine in registers. Thread
// t owns block pairs t, t + 8, t + 16, t + 24 and t + 32 (the last only for t < 7). In the 64-lane halving tree of
// KernelS TREE (lanes >= 39 zero) level 1 adds lane l and lane l + 32 (l < 32), level 2 lane l and l + 16, level 3
// lane l and l + 8, so lanes t, t + 8, t + 16 and t + 24 of level 1 and lanes t and t + 8 of level 2 are sums of
// partials of thread t only. Per (row, r) the thread forms
//   H[t] = p_t + p_{t+32} (p_7 + 0 for t = 7), H[t+8] = p_{t+8} + 0, H[t+16] = p_{t+16} + 0, H[t+24] = p_{t+24} + 0,
//   H2[t] = H[t] + H[t+16], H2[t+8] = H[t+8] + H[t+24], H3[t] = H2[t] + H2[t+8],
// the additions KernelS TREE makes on the same operands, and stores H3[t] (8 partials per (row, r) instead of 39). The
// combine runs levels 4..6 (lane l + lane l + 4, then l + l + 2, then 0 + 1), 8 weight rows side by side, so every
// output is the KernelS TREE result. The block pairs are walked in the order t, t + 32, t + 16, t + 8, t + 24, each a
// segment of the Seg ring, which runs on into the next one; at most three (row, r) vectors are live.
template <int RPW, int MTB, int D, int PF>
struct KernelD {
    static constexpr int KT = 39, KTH = 8, NR = 6656;
    using SG = Seg<KT, RPW, NR, MTB, D, PF>;
    static constexpr size_t ROWB = (size_t)KT * 196;
    static constexpr int NW = NR / RPW;
    static constexpr uint32_t PARTSZ = (uint32_t)(KTH * MTB * RPW) * 4u;   // one partial buffer
    static constexpr uint32_t SLM_TOTAL = SLM_PART + 2 * PARTSZ;
    static_assert(MTB == 3 || MTB == 4, "tile ladder: 3-row kernel for m <= 3, 4-row kernel above");
    static_assert(NR % RPW == 0 && RPW % 8 == 0, "no row tail, 8-row combine vectors");
    static_assert(SLM_TOTAL <= 65536, "SLM budget");

    const uint8_t* w;
    const float* x;
    float* y;
    int m;

    // Partials of block pair t + 8 p for the MT rows of the tile into PV; the ring runs on into block pair t + 8 pn
    // (pn < 0: block pair t of the next tile when more, else nothing).
    template <int MT>
    static ESIMD_INLINE void pass(int p, int pn, bool more, Slot (&s)[D], const uint8_t* wp, const float* xt, int r0,
                                  simd<float, MT * RPW>& PV, const Consts& cs) {
        simd<float, MT * 512> X;
        SG::template load_x<MT>(X, xt + (size_t)(p * KTH) * 512, r0);
        const uint8_t* wn = pn >= 0 ? wp + (size_t)(pn * KTH) * 196 : wp;
        SG::template seg<MT>(s, wp + (size_t)(p * KTH) * 196, wn, pn >= 0 || more, X, PV, cs);
    }

    // Input rows r0 .. r0 + MT - 1 against the work-group's RPW weight rows; partials in SLM buffer par.
    template <int MT>
    static ESIMD_INLINE void tile(int r0, int par, bool more, Slot (&s)[D], const uint8_t* wp, const float* xt,
                                  float* y, uint32_t wgrow0, int t, const Consts& cs) {
        const bool p4 = t < 7;   // block pair t + 32 exists
        simd<float, MT * RPW> A, B, P;
        pass<MT>(0, p4 ? 4 : 2, more, s, wp, xt, r0, A, cs);
        if (p4) {
            pass<MT>(4, 2, more, s, wp, xt, r0, P, cs);
            A = A + P;     // H[t] = p_t + p_{t+32}
        } else {
            A = A + 0.f;   // H[7] = p_7 + 0
        }
        pass<MT>(2, 1, more, s, wp, xt, r0, P, cs);
        P = P + 0.f;       // H[t+16]
        A = A + P;         // H2[t] = H[t] + H[t+16]
        pass<MT>(1, 3, more, s, wp, xt, r0, B, cs);
        B = B + 0.f;       // H[t+8]
        pass<MT>(3, -1, more, s, wp, xt, r0, P, cs);
        P = P + 0.f;       // H[t+24]
        B = B + P;         // H2[t+8] = H[t+8] + H[t+24]
        A = A + B;         // H3[t] = H2[t] + H2[t+8]

        const uint32_t pbase = SLM_PART + (uint32_t)par * PARTSZ;
#pragma unroll
        for (int r = 0; r < MT; ++r)
            slm_block_store<float, RPW>(pbase + (uint32_t)((t * MTB + r) * RPW) * 4u, A.template select<RPW, 1>(r * RPW));
        fence<memory_kind::local>();
        barrier();
        constexpr int CH = RPW / 8;
        constexpr uint32_t VS = (uint32_t)(MTB * RPW) * 4u;   // stride between the H3 of thread l and of thread l + 1
        for (int i = t; i < MT * CH; i += KTH) {
            const int r = i / CH;
            const int jc = (i - r * CH) * 8;
            const uint32_t o = pbase + (uint32_t)(r * RPW + jc) * 4u;
            simd<float, 64> H3;   // H3[8 l + c] = lane l of weight row jc + c
#pragma unroll
            for (int l = 0; l < KTH; ++l) H3.template select<8, 1>(8 * l) = slm_block_load<float, 8>(o + (uint32_t)l * VS);
            simd<float, 32> H4 = H3.template select<32, 1>(0) + H3.template select<32, 1>(32);
            simd<float, 16> H5 = H4.template select<16, 1>(0) + H4.template select<16, 1>(16);
            simd<float, 8> sum = H5.template select<8, 1>(0) + H5.template select<8, 1>(8);
            block_store<float, 8>(y + (size_t)(r0 + r) * NR + wgrow0 + (uint32_t)jc, sum);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM_TOTAL>();
        const int t = (int)it.get_local_id(0);
        const uint32_t wgrow0 = (uint32_t)it.get_group(0) * RPW;
        const uint8_t* wp = w + (size_t)wgrow0 * ROWB + (size_t)t * 196;
        const float* xt = x + (size_t)t * 512;

        Slot s[D];
#pragma unroll
        for (int d = 0; d < D - 1; ++d) issue(s[d], wp + (size_t)d * ROWB);  // first DRAM loads do not wait for the table
        switch (t) {
            case 0: mg_vfy_l::fill_grid<0>(); break;
            case 1: mg_vfy_l::fill_grid<1>(); break;
            case 2: mg_vfy_l::fill_grid<2>(); break;
            case 3: mg_vfy_l::fill_grid<3>(); break;
            default: break;
        }
        Consts cs;
        {
            simd<uint32_t, 64> e(0, 1);
            cs.hs = 28 - 4 * (e & 1);
            simd<uint32_t, 32> j(0, 1);
            cs.sh = (j & 3) * 7;
        }
        barrier();  // grid table visible

        // Tile ladder of Kernel: MTB-row tiles, then the remainder as one 3-, 2- or 1-row tile.
        int r0 = 0, par = 0;
        while (r0 < m) {
            const int rem = m - r0;
            if (rem >= MTB) {
                tile<MTB>(r0, par, rem > MTB, s, wp, xt, y, wgrow0, t, cs);
                r0 += MTB;
            } else if (rem == 2) {
                tile<2>(r0, par, false, s, wp, xt, y, wgrow0, t, cs);
                r0 += 2;
            } else {
                // rem is 1, or 3 in the 4-row kernel only: with MTB == 3 a 3-row remainder takes the branch above, so the
                // 3-row tile exists only in the MTB >= 4 instantiation (no constant-false rem == 3 test for MTB == 3)
                if constexpr (MTB >= 4) {
                    if (rem == 3) {
                        tile<3>(r0, par, false, s, wp, xt, y, wgrow0, t, cs);
                        r0 += 3;
                    } else {
                        tile<1>(r0, par, false, s, wp, xt, y, wgrow0, t, cs);
                        r0 += 1;
                    }
                } else {
                    tile<1>(r0, par, false, s, wp, xt, y, wgrow0, t, cs);
                    r0 += 1;
                }
            }
            par ^= 1;
        }
    }
};

template <int RPW, int MTB, int D, int PF>
inline void launchD(sycl::queue& q, const void* w, const float* x, float* y, int m) {
    using K = KernelD<RPW, MTB, D, PF>;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t)K::NW * K::KTH, K::KTH), sexp::properties{iexp::grf_size<256>},
                       K{(const uint8_t*)w, x, y, m});
    });
}
}  // namespace mg_vfy_xs

#define MG_VFY_L_TRY_END(NAME)                                                            \
    catch (const sycl::exception& e) {                                                    \
        std::fprintf(stderr, "[LAIATH] " NAME " error: %s\n", e.what());                  \
        return -2;                                                                        \
    } catch (const std::exception& e) {                                                   \
        std::fprintf(stderr, "[LAIATH] " NAME " error: %s\n", e.what());                  \
        return -3;                                                                        \
    } catch (...) {                                                                       \
        std::fprintf(stderr, "[LAIATH] " NAME " unknown foreign exception\n");            \
        return -4;                                                                        \
    }

// Verify attn q and attn output gate: two IQ3_XXS 4096 x 6656 weights, one shared x [m, 6656], one launch
// (mg_vfy_xs KT 13, RPW 32: 256 work-groups; 3-row tile kernel for m <= 3, 4-row above). Row r of output0 / output1 is
// bit-identical to laiath_muse_glimmer_iq3xxs_decode_m1_pair on input row r.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf(
    const void*  weight0,  // IQ3_XXS [nrows, ncols / 256, 98] (attn q)
    const void*  weight1,  // IQ3_XXS [nrows, ncols / 256, 98] (attn output gate)
    const float* input,    // f32 [m, ncols], read by both
    float*       output0,  // f32 [m, nrows] = input . weight0^T
    float*       output1,  // f32 [m, nrows] = input . weight1^T
    int m, int nrows, int ncols)
{
    using namespace mg_vfy_l;
    if (nrows != 4096 || ncols != 6656 || !m_ok(m)) return -1;
    if (!weight0 || !weight1 || !input || !output0 || !output1) return -1;
    if (!aligned4(weight0) || !aligned4(weight1) || !aligned4(input) || !aligned4(output0) || !aligned4(output1))
        return -1;
    if (!mg_vfy_xs::aligned16(output0) || !mg_vfy_xs::aligned16(output1))
        return laiath_muse_glimmer_verify_iq3xxs_qgate_pair(weight0, weight1, input, output0, output1, m, nrows, ncols);
    try {
        sycl::queue& q = mg_vfy_lgrf_queue();
        if (m <= 3) mg_vfy_xs::launch<13, 32, 4096, 3>(q, weight0, weight1, input, output0, output1, m);
        else mg_vfy_xs::launch<13, 32, 4096, 4>(q, weight0, weight1, input, output0, output1, m);
        return 0;
    } MG_VFY_L_TRY_END("muse_glimmer_verify_iq3xxs_qgate_pair_lgrf")
}

// Verify ffn gate and ffn up: two IQ3_XXS 19968 x 6656 weights, one shared x [m, 6656], one launch (mg_vfy_xs KT 13,
// RPW 64: 624 work-groups; 3-row tile kernel for m <= 3, 4-row above). Row r of output0 / output1 is bit-identical to
// laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up on input row r.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf(
    const void*  weight0,  // IQ3_XXS [nrows, ncols / 256, 98] (ffn gate)
    const void*  weight1,  // IQ3_XXS [nrows, ncols / 256, 98] (ffn up)
    const float* input,    // f32 [m, ncols], read by both
    float*       output0,  // f32 [m, nrows] = input . weight0^T
    float*       output1,  // f32 [m, nrows] = input . weight1^T
    int m, int nrows, int ncols)
{
    using namespace mg_vfy_l;
    if (nrows != 19968 || ncols != 6656 || !m_ok(m)) return -1;
    if (!weight0 || !weight1 || !input || !output0 || !output1) return -1;
    if (!aligned4(weight0) || !aligned4(weight1) || !aligned4(input) || !aligned4(output0) || !aligned4(output1))
        return -1;
    if (!mg_vfy_xs::aligned16(output0) || !mg_vfy_xs::aligned16(output1))
        return laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(weight0, weight1, input, output0, output1, m, nrows, ncols);
    try {
        sycl::queue& q = mg_vfy_lgrf_queue();
        if (m <= 3) mg_vfy_xs::launch<13, 64, 19968, 3>(q, weight0, weight1, input, output0, output1, m);
        else mg_vfy_xs::launch<13, 64, 19968, 4>(q, weight0, weight1, input, output0, output1, m);
        return 0;
    } MG_VFY_L_TRY_END("muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf")
}

// Verify attn output: one IQ3_XXS 6656 x 4096 weight (mg_vfy_xs::KernelS KT 8 threads, RPW 64: 104 work-groups, SEQ;
// 3-row tile kernel for m <= 3, 4-row above). Row r is bit-identical to laiath_muse_glimmer_iq3xxs_decode_m1_attn_out on input row r. Output not
// 16-byte aligned: the main-DLL entry laiath_muse_glimmer_verify_iq3xxs_attn_out runs (same bits).
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf(
    const void*  weight,   // IQ3_XXS [nrows, ncols / 256, 98]
    const float* input,    // f32 [m, ncols]
    float*       output,   // f32 [m, nrows]
    int m, int nrows, int ncols)
{
    using namespace mg_vfy_l;
    if (nrows != 6656 || ncols != 4096 || !m_ok(m)) return -1;
    if (!weight || !input || !output) return -1;
    if (!aligned4(weight) || !aligned4(input) || !aligned4(output)) return -1;
    if (!mg_vfy_xs::aligned16(output))
        return laiath_muse_glimmer_verify_iq3xxs_attn_out(weight, input, output, m, nrows, ncols);
    try {
        sycl::queue& q = mg_vfy_lgrf_queue();
        if (m <= 3) mg_vfy_xs::launch1<8, 8, 64, 6656, 3, false>(q, weight, input, output, m);
        else mg_vfy_xs::launch1<8, 8, 64, 6656, 4, false>(q, weight, input, output, m);
        return 0;
    } MG_VFY_L_TRY_END("muse_glimmer_verify_iq3xxs_attn_out_lgrf")
}

// Verify ffn down: one IQ3_XXS 6656 x 19968 weight (mg_vfy_xs::KernelD: 39 block pairs on 8 threads, 5 passes, TREE
// levels 1..3 in registers; m <= 3: 3-row tile kernel, RPW 32 (208 work-groups), 2-slot ring plus a prefetch 4 rows
// ahead; m >= 4: 4-row tile kernel, RPW 8 (832 work-groups), 2-slot ring). A 39-thread work-group does not launch at
// grf_size<256> on B70 (32 threads at most per work-group there), hence the block pairs are shared by fewer threads.
// Standalone per call on B70 (synthetic weights, 14 rotating copies, vs the KernelS RPW 8 entry): m = 3 146 vs
// 163 us, m = 2 132 vs 148 us, m = 4..16 about 2.4% less. Row r is bit-identical to laiath_dequant_matvec_iq3_xxs
// (iq3xxs_rr_esimd body) on input row r. Output not 16-byte aligned: the main-DLL entry
// laiath_muse_glimmer_verify_iq3xxs_ffn_down runs (same bits).
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf(
    const void*  weight,   // IQ3_XXS [nrows, ncols / 256, 98]
    const float* input,    // f32 [m, ncols]
    float*       output,   // f32 [m, nrows]
    int m, int nrows, int ncols)
{
    using namespace mg_vfy_l;
    if (nrows != 6656 || ncols != 19968 || !m_ok(m)) return -1;
    if (!weight || !input || !output) return -1;
    if (!aligned4(weight) || !aligned4(input) || !aligned4(output)) return -1;
    if (!mg_vfy_xs::aligned16(output))
        return laiath_muse_glimmer_verify_iq3xxs_ffn_down(weight, input, output, m, nrows, ncols);
    try {
        sycl::queue& q = mg_vfy_lgrf_queue();
        if (m <= 3) mg_vfy_xs::launchD<32, 3, 2, 4>(q, weight, input, output, m);
        else mg_vfy_xs::launchD<8, 4, 2, 0>(q, weight, input, output, m);
        return 0;
    } MG_VFY_L_TRY_END("muse_glimmer_verify_iq3xxs_ffn_down_lgrf")
}

#ifdef LAIATH_MG_VFY_XS_NEGATIVE_CONTROL
// Negative control: RPW 24 does not divide 4096 rows, MTB 5 is outside the tile ladder;
// both instantiations must fail a static_assert.
template struct mg_vfy_xs::Kernel<13, 24, 4096, 3>;
template struct mg_vfy_xs::Kernel<13, 32, 4096, 5>;
// KernelS: 40 threads for 39 block pairs (a thread without a block pair), RPW 12 (not a multiple of 8, does not divide
// 6656 rows); both must fail a static_assert.
template struct mg_vfy_xs::KernelS<39, 40, 8, 6656, 3, true>;
template struct mg_vfy_xs::KernelS<39, 8, 12, 6656, 3, true>;
// KernelD: RPW 24 does not divide 6656 rows; a prefetch distance below the ring depth (PF 2, D 4); both must fail a
// static_assert.
template struct mg_vfy_xs::KernelD<24, 3, 2, 4>;
template struct mg_vfy_xs::KernelD<32, 3, 4, 2>;
#endif
