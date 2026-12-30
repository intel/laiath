// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer IQ3_XXS m-row verify GEMVs on DPAS, LGRF DLL (grf_size<256>). Muse only. Exported symbols:
//   laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf  (two 4096 x 6656 weights: attn q, attn output gate)
//   laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf (two 19968 x 6656 weights: ffn gate, ffn up)
//   laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf    (6656 x 4096)
//   laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf    (6656 x 19968, caller scratch for the three K slices)
// Input f32 [m, ncols] row-major, outputs f32 [m, nrows] row-major (one per weight), m 1..16, weights in the in-place
// GGUF IQ3_XXS layout [nrows, ncols / 256, 98] (no repack). rc 0 ok; -1 declined before any launch (other shape, m
// outside 1..16, a null pointer, a weight / input / scratch pointer not 4-byte aligned, an output not 16-byte aligned,
// ffn down scratch shorter than 3 x 16 x 6656 floats; outputs untouched); -2..-4 on an exception. A decline never calls
// another entry: the shipped entries (esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp) compute a different summation, so
// a fallback would switch the numerics class of the call.
//
// Reuse before new: the mg_vfy_xs tile ladder of esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp cannot take DPAS by a
// template parameter: its operand layout (x SoA per lane, weights decoded to f32 per lane), its x arithmetic (f32, no
// hi / lo split) and its reduction (per-lane FMA chains + halving trees, bit-equal to the AR decode entries) all differ
// from the DPAS form below. That file is not edited. Borrowed from esimd_muse_glimmer_prefill_iq3xxs_gemm_lgrf.cpp:
// lane = weight row lsc_gather of the raw block with per-row byte offsets, and the spread sign word.
//
// Kernel (namespace mg_vfy_dpk, template Kernel<KT, NR, ROWB, XS, NU, MT, RB>):
// - Work-group = KT threads; thread t owns IQ3 block t (columns 256 t .. 256 t + 255) of the work-group's K slice of
//   every row. A row group = 16 consecutive weight rows (the 16 DPAS N lanes); a work-group walks RB consecutive row
//   groups of one unit. Units: the two weights of a pair (NU 2), or the three K slices of ffn down (NU 3: slice u =
//   blocks 26 u .. 26 u + 25, weight base + 2548 u bytes, x columns + 6656 u, its own partial plane).
// - B operand (weights): lane n = weight row n0 + n; 25 raw dwords per row from the dword at or below the block start
//   (lsc_gather 8 + 8 + 8 + 1 dwords). Grid entries come from an SLM table of grid x (2 s + 1) as fp16 (exact: at most
//   62 x 31 = 1922 < 2048), gathered with VS 2 so the result is already in VNNI row order; the sign XOR is applied per
//   VNNI dword row. A operand (x): per input row r and block t, e = 14 - floor(log2 max|x|) clamped to [-64, 64],
//   xs = x 2^e (exact), hi = fp16_rne(xs), lo = fp16_rne(xs - hi); rows 2 r' (hi) and 2 r' + 1 (lo) of a 4-row tile,
//   RC fixed at 8 (rows >= m are zero), so the DPAS instruction is the same for every m.
// - Per row group: 16 chunks of 16 k, one dpas<8, 8> per chunk and tile (MT 1 for m <= 4, MT 2 for m 5..8), chained
//   over the 16 chunks of the block in k order (one fp32 chain per output). Then p = (hi + lo) x (d / 4 x 2^-e) per
//   (row, column), stored to an SLM partial buffer (two buffers by row-group parity, one barrier per row group: buffer
//   p is rewritten at row group i + 2 only after every thread passed the barrier of i + 1, which it reaches after its
//   combine of i), and the KT partials of each (row, column) are summed p_0 + p_1 + ... left to right.
// - Raw block loads run one row group ahead (two-slot ring); grid gathers run one chunk ahead (prefetch depth 1).
// - m 9..16: two launches of the m <= 8 kernel (rows 0..7, then rows 8..m-1 with x and outputs offset by 8 rows).
// - ffn down: K 19968 = three 6656 slices (a 78-thread work-group does not launch at grf_size<256>; 32 at most), each
//   slice writes its m x 6656 partial plane into the caller's scratch [3][16][6656], then the Comb3 launch forms
//   y = (s0 + s1) + s2.
//
// NUMERICS: row r depends only on input row r and the weights: fixed tile position (row r always in tile r / 4, A rows
// 2 (r % 4) and 2 (r % 4) + 1), fixed RC 8, fixed chunk and combine order, no atomics; so row r is bit-identical for
// every m and run to run. Error per element |y - exact| <= 2^-19 x sum_k |w_k x_k| (x carried to about 22 bits
// relative to its block max; products grid x (2 s + 1) x hi / lo exact in fp32). Not bit-identical to the shipped
// verify entries or the AR decode entries (different summation and x rounding): the caller selects this class
// explicitly. Built with the deterministic fp flags of build.rs (compile_objects_parallel applies them to LGRF TUs).

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <exception>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

namespace mg_vfy_dpk {
using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace sexp = sycl::ext::oneapi::experimental;
namespace iexp = sycl::ext::intel::experimental;
using half = sycl::half;

static sycl::queue& active_queue() {
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[LAIATH-LGRF-MGVFYDP] FATAL: main DLL active queue is null (laiath_gpu_init not called)\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

// IQ3_XXS grid, verbatim copy of mg_iq3xxs_dec::GRID in esimd_dequant_matvec.cpp (ggml iq3xxs_grid); the LGRF DLL is a
// separate device image.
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

constexpr int MMAX = 16;
constexpr uint32_t SLM_TAB = 0;         // [s][q] 4 halves = grid x (2 s + 1): 16 x 256 x 8 B
constexpr uint32_t SLM_GRID0 = 32768;   // base grid, 256 u32
constexpr uint32_t SLM_PART = 33792;    // partial buffers
constexpr int GW = 128;                 // grid gather result per chunk (dwords)
constexpr int PD = 1, NS = 2;           // grid gathers run PD chunks ahead, NS slots
constexpr size_t DOWN_SLICE = 6656;     // ffn down K slice (26 blocks)
constexpr size_t DOWN_SCRATCH_FLOATS = 3 * (size_t)MMAX * 6656;   // [3][16][6656] partial planes

inline bool aligned4(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0; }
inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
inline bool m_ok(int m) { return m >= 1 && m <= MMAX; }

template <int NE>
ESIMD_INLINE simd<uint32_t, 16 * NE> gat(const uint32_t* w32, simd<uint32_t, 16> off) {
    return xesimd::lsc_gather<uint32_t, NE, xesimd::lsc_data_size::u32, xesimd::cache_hint::cached,
                              xesimd::cache_hint::cached, 16, uint32_t>(w32, off);
}

template <int N>
ESIMD_INLINE simd<float, N> vmax(simd<float, 2 * N> v) {
    simd<float, N> a = v.template select<N, 1>(0);
    simd<float, N> b = v.template select<N, 1>(N);
    return max(a, b);
}

// 25 dwords of row n0 + n from byte boff (the dword at or below the block start) into R ([dword][row]). Reads bytes
// [boff, boff + 100) of each row: the block plus at most 2 bytes before (odd block) or after (even block). An even block
// is never the last block of a row or slice (every row and slice has an even block count), so the read stays inside the
// weight.
template <uint32_t ROWB>
ESIMD_INLINE void load(simd<uint32_t, 400>& R, const uint32_t* w32, uint32_t n0, uint32_t boff) {
    simd<uint32_t, 16> off = (simd<uint32_t, 16>(0, 1) + n0) * ROWB + boff;
    R.template select<128, 1>(0) = gat<8>(w32, off);
    R.template select<128, 1>(128) = gat<8>(w32, off + 32u);
    R.template select<128, 1>(256) = gat<8>(w32, off + 64u);
    R.template select<16, 1>(384) = gat<1>(w32, off + 96u);
}

// Aux word of sub-block sb. Even block: the word straddles window dwords 16 + sb and 17 + sb, so it is assembled from
// their high and low halfwords by a region move. The shift form (a >> 16) | (b << 16) gives the same bits but becomes a
// funnel shift that crashes the oneAPI 2026.1 AOT compiler (ocloc, lnl / ptl / bmg: "VLD: Failed to compile SPIR-V",
// error -11); the JIT path compiles either form.
template <bool ODD>
ESIMD_INLINE simd<uint32_t, 16> auxw(simd<uint32_t, 400>& R, int sb) {
    if constexpr (ODD) {
        return R.template select<16, 1>(16 * (17 + sb));
    } else {
        simd<uint32_t, 16> a = R.template select<16, 1>(16 * (16 + sb));
        simd<uint32_t, 16> b = R.template select<16, 1>(16 * (17 + sb));
        simd<uint16_t, 32> o;
        o.template select<16, 2>(0) = a.template bit_cast_view<uint16_t>().template select<16, 2>(1);
        o.template select<16, 2>(1) = b.template bit_cast_view<uint16_t>().template select<16, 2>(0);
        return o.template bit_cast_view<uint32_t>();
    }
}

// SLM byte offsets of the 4 grid entries of chunk c (lane e * 16 + row): (s << 11) | (q << 3).
template <bool ODD>
ESIMD_INLINE simd<uint32_t, 64> goffs(simd<uint32_t, 400>& R, int c) {
    simd<uint32_t, 16> aux = auxw<ODD>(R, c >> 1);
    simd<uint32_t, 16> s11 = (aux >> 17) & 0x7800u;
    constexpr int QS = 3;
    constexpr uint32_t QM = 0xffu << QS;
    simd<uint32_t, 64> goff;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int p = (ODD ? 4 : 2) + 4 * c + e;   // byte of grid index 4 c + e in the window
        const int j = p >> 2, bb = p & 3;
        simd<uint32_t, 16> dw = R.template select<16, 1>(16 * j);
        simd<uint32_t, 16> q;
        if (bb == 0) q = (dw << QS) & QM;
        else q = (dw >> (8 * bb - QS)) & QM;
        goff.template select<16, 1>(16 * e) = q | s11;
    }
    return goff;
}

template <bool ODD>
ESIMD_INLINE simd<uint32_t, GW> ggat(simd<uint32_t, 400>& R, int c) {
    return slm_gather<uint32_t, 128, 2>(goffs<ODD>(R, c));   // [vs][e][row]
}

template <int KT, int NR, uint32_t ROWB, int XS, int NU, int MT, int RB>
struct Kernel {
    static constexpr int NG = NR / 16;
    static constexpr int NWG = NG / RB;
    static constexpr int RT = 4 * MT;
    static constexpr uint32_t PARTSZ = (uint32_t)(KT * 16 * RT) * 4u;   // one partial buffer
    static constexpr uint32_t SLM_TOTAL = SLM_PART + 2 * PARTSZ;
    static_assert(MT == 1 || MT == 2, "1 or 2 four-row tiles (m <= 8)");
    static_assert(NR % 16 == 0 && NG % RB == 0, "no row-group tail");
    static_assert(RB % 2 == 0, "two-slot ring walks row groups in pairs");
    static_assert(KT >= 16 && KT <= 32 && KT % 2 == 0, "threads 0..15 build the table; 32 LGRF threads at most; even blocks");
    static_assert(ROWB % 4 == 0 && ROWB >= (uint32_t)KT * 98u, "dword row pitch, the slice fits in a row");
    static_assert(XS >= KT * 256, "x row holds the slice");
    static_assert(NU >= 1 && NU <= 3, "1..3 units");
    static_assert(SLM_TOTAL <= 65536, "SLM budget");

    const uint8_t* w0; const uint8_t* w1;   // unit weight bases (block 0 of the unit's slice)
    const float* x;                         // row stride XS
    float* y0; float* y1;                   // unit outputs, row stride NR
    int m;
    const uint8_t* w2; float* y2;
    int xo1, xo2;                           // unit x column offsets (unit 0: 0)

    // B tiles of one row group (raw block bytes R) against A; fp32 chains over the 16 chunks into cg0 (rows 0..3) and
    // cg1 (rows 4..7, MT 2).
    template <bool ODD>
    static ESIMD_INLINE void rowgroup(simd<uint32_t, 400>& R, simd<half, MT * 2048>& A, simd<float, 128>& cg0,
                               simd<float, 128>& cg1) {
        simd<uint32_t, GW * NS> GR;
    #pragma unroll
        for (int c = 0; c < PD; ++c) GR.template select<GW, 1>(GW * c) = ggat<ODD>(R, c);
    #pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c + PD < 16) GR.template select<GW, 1>(GW * ((c + PD) % NS)) = ggat<ODD>(R, c + PD);
            simd<uint32_t, 16> aux = auxw<ODD>(R, c >> 1);
            simd<uint32_t, 32> E2;
    #pragma unroll
            for (int gl = 0; gl < 2; ++gl) {
                const int g = 2 * (c & 1) + gl;
                simd<uint32_t, 16> s7;
                if (g == 0) s7 = aux & 127u;
                else s7 = (aux >> (7 * g)) & 127u;
                simd<uint32_t, 16> sg = s7 | ((cbit(s7) & 1u) << 7);
                E2.template select<16, 1>(16 * gl) = sg * 0x8001u;   // sg | sg << 15
            }
            simd<uint32_t, 128> B;
    #pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
                const int e = kp >> 1, vs = kp & 1, gl = kp >> 2, mm = kp & 3;
                simd<uint32_t, 16> gv = GR.template select<16, 1>(GW * (c % NS) + vs * 64 + e * 16);
                simd<uint32_t, 16> ev = E2.template select<16, 1>(16 * gl);
                B.template select<16, 1>(16 * kp) = gv ^ ((ev << (15 - 2 * mm)) & 0x80008000u);
            }
            simd<half, 256> Bh = B.template bit_cast_view<half>();
            simd<half, 128> a0 = A.template select<128, 1>(c * 128);
            if (c == 0) cg0 = xmx::dpas<8, 8, float, half, half>(Bh, a0);
            else cg0 = xmx::dpas<8, 8, float, float, half, half>(cg0, Bh, a0);
            if constexpr (MT == 2) {
                simd<half, 128> a1 = A.template select<128, 1>(2048 + c * 128);
                if (c == 0) cg1 = xmx::dpas<8, 8, float, half, half>(Bh, a1);
                else cg1 = xmx::dpas<8, 8, float, float, half, half>(cg1, Bh, a1);
            }
        }
    }

    static ESIMD_INLINE void step(simd<uint32_t, 400>& R, simd<half, MT * 2048>& A, const simd<float, RT>& INV,
                                  bool odd, int par, int t, int m, uint32_t n0, float* y) {
        simd<float, 128> cg0, cg1;
        if (odd) rowgroup<true>(R, A, cg0, cg1);
        else rowgroup<false>(R, A, cg0, cg1);
        simd<uint32_t, 16> dw0 = R.template select<16, 1>(0);
        simd<uint32_t, 16> d32 = odd ? (dw0 >> 16) : (dw0 & 0xffffu);
        simd<uint16_t, 16> d16 = convert<uint16_t>(d32);
        simd<float, 16> dq = convert<float>(d16.template bit_cast_view<half>().read()) * 0.25f;
        const uint32_t pbase = SLM_PART + (uint32_t)par * PARTSZ;
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int rr = r & 3;
            simd<float, 16> h, l;
            if (r < 4) { h = cg0.template select<16, 1>((2 * rr) * 16); l = cg0.template select<16, 1>((2 * rr + 1) * 16); }
            else { h = cg1.template select<16, 1>((2 * rr) * 16); l = cg1.template select<16, 1>((2 * rr + 1) * 16); }
            simd<float, 16> f = dq * INV[r];
            simd<float, 16> p = (h + l) * f;
            slm_block_store<float, 16>(pbase + (uint32_t)((t * RT + r) * 16) * 4u, p);
        }
        fence<memory_kind::local>();
        barrier();
        // Combine: item (r, half of the 16 rows) for r < m; partials of threads 0..KT-1 summed left to right.
        for (int it = t; it < 2 * m; it += KT) {
            const int r = it >> 1, hf = it & 1;
            const uint32_t o = pbase + (uint32_t)(r * 16 + hf * 8) * 4u;
            constexpr uint32_t VS = (uint32_t)(RT * 16) * 4u;
            simd<float, 8> s = slm_block_load<float, 8>(o);
#pragma unroll
            for (int tt = 1; tt < KT; ++tt) s += slm_block_load<float, 8>(o + (uint32_t)tt * VS);
            block_store<float, 8>(y + (size_t)r * NR + n0 + (uint32_t)(hf * 8), s);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM_TOTAL>();
        const int t = (int)it.get_local_id(0);
        const int g = (int)it.get_group(0);
        int u = 0;   // uniform per work-group
        const uint8_t* w = w0;
        float* y = y0;
        int xo = 0;
        if constexpr (NU == 2) {
            u = g >= NWG ? 1 : 0;
            w = u ? w1 : w0; y = u ? y1 : y0; xo = u ? xo1 : 0;
        } else if constexpr (NU == 3) {
            u = g / NWG;
            w = u == 0 ? w0 : (u == 1 ? w1 : w2);
            y = u == 0 ? y0 : (u == 1 ? y1 : y2);
            xo = u == 0 ? 0 : (u == 1 ? xo1 : xo2);
        }
        const int G0 = (g - u * NWG) * RB;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w);
        const uint32_t boff = (98u * (uint32_t)t) & ~3u;
        const bool odd = (t & 1) != 0;

        simd<uint32_t, 400> RA, RBs;
        load<ROWB>(RA, w32, (uint32_t)G0 * 16u, boff);   // first DRAM loads do not wait for the tables

        if (t < 4) {
            simd<uint32_t, 64> gq;
#pragma unroll
            for (int j = 0; j < 64; ++j) gq[j] = GRID[(t * 64 + j) & 255];
            slm_block_store<uint32_t, 64>(SLM_GRID0 + (uint32_t)t * 256u, gq);
        }

        // x tiles: rows 4 i + r' of block t, scaled by 2^e (per row and block), split into fp16 hi / lo.
        simd<half, MT * 2048> A = 0;
        simd<float, RT> INV = 0.f;
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            if (r < m) {
                const float* xp = x + (size_t)r * XS + (size_t)xo + (size_t)t * 256;
                simd<float, 256> xr;
#pragma unroll
                for (int q = 0; q < 4; ++q) xr.template select<64, 1>(64 * q) = block_load<float, 64>(xp + 64 * q);
                simd<float, 256> ax = abs(xr);
                simd<float, 128> m1 = vmax<128>(ax);
                simd<float, 64> m2 = vmax<64>(m1);
                simd<float, 32> m3 = vmax<32>(m2);
                simd<float, 16> m4 = vmax<16>(m3);
                simd<float, 8> m5 = vmax<8>(m4);
                simd<float, 4> m6 = vmax<4>(m5);
                simd<float, 2> m7 = vmax<2>(m6);
                simd<float, 1> m8 = vmax<1>(m7);
                const uint32_t ub = m8.template bit_cast_view<uint32_t>()[0];
                int e = 14 - ((int)((ub >> 23) & 255u) - 127);
                e = e < -64 ? -64 : (e > 64 ? 64 : e);
                simd<uint32_t, 1> sb = (uint32_t)(e + 127) << 23;
                simd<uint32_t, 1> ib = (uint32_t)(127 - e) << 23;
                const float sc = sb.template bit_cast_view<float>()[0];
                INV[r] = ib.template bit_cast_view<float>()[0];
                simd<float, 256> xs = xr * sc;
                simd<half, 256> hi = xs;
                simd<float, 256> hf = hi;
                simd<float, 256> rem = xs - hf;
                simd<half, 256> lo = rem;
                const int i = r >> 2, rr = r & 3;
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    A.template select<16, 1>(i * 2048 + c * 128 + (2 * rr) * 16) = hi.template select<16, 1>(16 * c);
                    A.template select<16, 1>(i * 2048 + c * 128 + (2 * rr + 1) * 16) = lo.template select<16, 1>(16 * c);
                }
            }
        }
        barrier();   // base grid visible

        if (t < 16) {   // table row s = t: grid x (2 s + 1) as 4 halves per entry
            const float f = (float)(2 * t + 1);
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                simd<uint32_t, 64> gq = slm_block_load<uint32_t, 64>(SLM_GRID0 + (uint32_t)qq * 256u);
                simd<half, 256> o;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    simd<float, 64> v = convert<float>((gq >> (8 * k)) & 0xffu) * f;
                    o.template select<64, 4>(k) = v;
                }
                simd<uint32_t, 128> ou = o.template bit_cast_view<uint32_t>();
                slm_block_store<uint32_t, 64>(SLM_TAB + (uint32_t)(t * 256 + qq * 64) * 8u, ou.template select<64, 1>(0));
                slm_block_store<uint32_t, 64>(SLM_TAB + (uint32_t)(t * 256 + qq * 64) * 8u + 256u,
                                              ou.template select<64, 1>(64));
            }
        }
        barrier();   // table visible

        for (int gi = 0; gi < RB; gi += 2) {
            const uint32_t n0 = (uint32_t)(G0 + gi) * 16u;
            load<ROWB>(RBs, w32, n0 + 16u, boff);
            step(RA, A, INV, odd, 0, t, m, n0, y);
            if (gi + 2 < RB) load<ROWB>(RA, w32, n0 + 32u, boff);
            step(RBs, A, INV, odd, 1, t, m, n0 + 16u, y);
        }
    }
};

// m <= 8 rows starting at input row r0 of every unit (x row r0, output row r0).
template <int KT, int NR, uint32_t ROWB, int XS, int NU, int RB>
static void run8(sycl::queue& q, const void* const* w, float* const* y, const int* xo, const float* x, int r0, int m) {
    auto go = [&](auto K) {
        using KK = decltype(K);
        const size_t nwg = (size_t)KK::NWG * NU;
        KK k{(const uint8_t*)w[0], (const uint8_t*)w[NU > 1 ? 1 : 0], x + (size_t)r0 * XS,
             y[0] + (size_t)r0 * NR, y[NU > 1 ? 1 : 0] + (size_t)r0 * NR, m,
             (const uint8_t*)w[NU > 2 ? 2 : 0], y[NU > 2 ? 2 : 0] + (size_t)r0 * NR, NU > 1 ? xo[1] : 0,
             NU > 2 ? xo[2] : 0};
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(nwg * KT, KT), sexp::properties{iexp::grf_size<256>}, k);
        });
    };
    if (m <= 4) go(Kernel<KT, NR, ROWB, XS, NU, 1, RB>{});
    else go(Kernel<KT, NR, ROWB, XS, NU, 2, RB>{});
}

// m 1..16: the m <= 8 kernel on rows 0..7, then on rows 8..m-1.
template <int KT, int NR, uint32_t ROWB, int XS, int NU, int RB>
static void run16(sycl::queue& q, const void* const* w, float* const* y, const int* xo, const float* x, int m) {
    run8<KT, NR, ROWB, XS, NU, RB>(q, w, y, xo, x, 0, m <= 8 ? m : 8);
    if (m > 8) run8<KT, NR, ROWB, XS, NU, RB>(q, w, y, xo, x, 8, m - 8);
}

// ffn down slice combine: y[i] = (s0[i] + s1[i]) + s2[i], i < n; planes us floats apart. 8 floats per item.
struct Comb3 {
    const float* s; float* y; size_t us;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t i = it.get_global_id(0) * 8;
        simd<float, 8> a = block_load<float, 8>(s + i);
        simd<float, 8> b = block_load<float, 8>(s + us + i);
        simd<float, 8> c = block_load<float, 8>(s + 2 * us + i);
        simd<float, 8> ab = a + b;
        block_store<float, 8>(y + i, ab + c);
    }
};
}  // namespace mg_vfy_dpk

#define MG_VFY_DPK_TRY_END(NAME)                                                          \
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

// Verify attn q and attn output gate on DPAS: two IQ3_XXS 4096 x 6656 weights, one shared x [m, 6656], one launch per
// 8 input rows (KT 26, 2 units, RB 16: 32 work-groups). Reuse: the mg_vfy_xs ladder of the shipped _lgrf entry cannot
// take DPAS by a parameter (operand layout, fp16 hi / lo x split and DPAS chain order differ; header of this file).
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(
    const void*  weight0,  // IQ3_XXS [nrows, ncols / 256, 98] (attn q)
    const void*  weight1,  // IQ3_XXS [nrows, ncols / 256, 98] (attn output gate)
    const float* input,    // f32 [m, ncols], read by both
    float*       output0,  // f32 [m, nrows] = input . weight0^T, 16-byte aligned
    float*       output1,  // f32 [m, nrows] = input . weight1^T, 16-byte aligned
    int m, int nrows, int ncols)
{
    using namespace mg_vfy_dpk;
    if (nrows != 4096 || ncols != 6656 || !m_ok(m)) return -1;
    if (!weight0 || !weight1 || !input || !output0 || !output1) return -1;
    if (!aligned4(weight0) || !aligned4(weight1) || !aligned4(input) || !aligned16(output0) || !aligned16(output1))
        return -1;
    try {
        sycl::queue& q = mg_vfy_dpk::active_queue();
        const void* w[3] = {weight0, weight1, weight1};
        float* y[3] = {output0, output1, output1};
        const int xo[3] = {0, 0, 0};
        run16<26, 4096, 2548, 6656, 2, 16>(q, w, y, xo, input, m);
        return 0;
    } MG_VFY_DPK_TRY_END("muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf")
}

// Verify ffn gate and ffn up on DPAS: two IQ3_XXS 19968 x 6656 weights, one shared x [m, 6656], one launch per 8 input
// rows (KT 26, 2 units, RB 78: 32 work-groups). Reuse: as the qgate pair entry above.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(
    const void*  weight0,  // IQ3_XXS [nrows, ncols / 256, 98] (ffn gate)
    const void*  weight1,  // IQ3_XXS [nrows, ncols / 256, 98] (ffn up)
    const float* input,    // f32 [m, ncols], read by both
    float*       output0,  // f32 [m, nrows] = input . weight0^T, 16-byte aligned
    float*       output1,  // f32 [m, nrows] = input . weight1^T, 16-byte aligned
    int m, int nrows, int ncols)
{
    using namespace mg_vfy_dpk;
    if (nrows != 19968 || ncols != 6656 || !m_ok(m)) return -1;
    if (!weight0 || !weight1 || !input || !output0 || !output1) return -1;
    if (!aligned4(weight0) || !aligned4(weight1) || !aligned4(input) || !aligned16(output0) || !aligned16(output1))
        return -1;
    try {
        sycl::queue& q = mg_vfy_dpk::active_queue();
        const void* w[3] = {weight0, weight1, weight1};
        float* y[3] = {output0, output1, output1};
        const int xo[3] = {0, 0, 0};
        run16<26, 19968, 2548, 6656, 2, 78>(q, w, y, xo, input, m);
        return 0;
    } MG_VFY_DPK_TRY_END("muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf")
}

// Verify attn output on DPAS: one IQ3_XXS 6656 x 4096 weight (K 4096 = 16 blocks: KT 16, 1 unit, RB 8: 52 work-groups
// per 8 input rows). Reuse: as the qgate pair entry above.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(
    const void*  weight,   // IQ3_XXS [nrows, ncols / 256, 98]
    const float* input,    // f32 [m, ncols]
    float*       output,   // f32 [m, nrows], 16-byte aligned
    int m, int nrows, int ncols)
{
    using namespace mg_vfy_dpk;
    if (nrows != 6656 || ncols != 4096 || !m_ok(m)) return -1;
    if (!weight || !input || !output) return -1;
    if (!aligned4(weight) || !aligned4(input) || !aligned16(output)) return -1;
    try {
        sycl::queue& q = mg_vfy_dpk::active_queue();
        const void* w[3] = {weight, weight, weight};
        float* y[3] = {output, output, output};
        const int xo[3] = {0, 0, 0};
        run16<16, 6656, 1568, 4096, 1, 8>(q, w, y, xo, input, m);
        return 0;
    } MG_VFY_DPK_TRY_END("muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf")
}

// Verify ffn down on DPAS: one IQ3_XXS 6656 x 19968 weight, K split into three 6656 slices (unit u = blocks
// 26 u .. 26 u + 25: weight base + 2548 u bytes, x columns + 6656 u; KT 26, 3 units, RB 8: 156 work-groups per 8 input
// rows), slice u into plane u of the caller's scratch ([3][16][6656] f32, rows < m written), then one Comb3 launch
// y = (s0 + s1) + s2. scratch must hold at least 3 x 16 x 6656 floats (the entry checks scratch_floats), must not
// overlap input or output, and is dead after the call (the engine passes the gate/up verify output slot, read by swiglu
// before the down projection). Reuse: as the qgate pair entry above.
extern "C" LAIATH_LGRF_API
int laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(
    const void*  weight,          // IQ3_XXS [nrows, ncols / 256, 98]
    const float* input,           // f32 [m, ncols]
    float*       output,          // f32 [m, nrows], 16-byte aligned
    float*       scratch,         // f32 [3][16][6656] slice partial planes
    int          scratch_floats,  // length of scratch in floats, >= 3 x 16 x 6656
    int m, int nrows, int ncols)
{
    using namespace mg_vfy_dpk;
    if (nrows != 6656 || ncols != 19968 || !m_ok(m)) return -1;
    if (!weight || !input || !output || !scratch) return -1;
    if (!aligned4(weight) || !aligned4(input) || !aligned16(output) || !aligned4(scratch)) return -1;
    if (scratch_floats < 0 || (size_t)scratch_floats < DOWN_SCRATCH_FLOATS) return -1;
    try {
        sycl::queue& q = mg_vfy_dpk::active_queue();
        constexpr size_t US = (size_t)MMAX * 6656;   // one plane
        const uint8_t* wb = (const uint8_t*)weight;
        const void* w[3] = {wb, wb + 2548, wb + 2 * 2548};
        float* y[3] = {scratch, scratch + US, scratch + 2 * US};
        const int xo[3] = {0, (int)DOWN_SLICE, 2 * (int)DOWN_SLICE};
        run16<26, 6656, 7644, 19968, 3, 8>(q, w, y, xo, input, m);
        const size_t n8 = (size_t)m * 6656 / 8;   // m x 832 items, a multiple of 32
        float* s = scratch;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(n8, 32), mg_vfy_dpk::Comb3{s, output, US});
        });
        return 0;
    } MG_VFY_DPK_TRY_END("muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf")
}

#ifdef LAIATH_MG_VFY_DPK_NEGATIVE_CONTROL
// Negative control: RB 12 does not divide the 256 row groups of the qgate weights, MT 3 is outside the tile set, RB 7 is
// odd (the two-slot ring walks row groups in pairs); each instantiation must fail a static_assert.
template struct mg_vfy_dpk::Kernel<26, 4096, 2548, 6656, 2, 1, 12>;
template struct mg_vfy_dpk::Kernel<26, 4096, 2548, 6656, 2, 3, 16>;
template struct mg_vfy_dpk::Kernel<16, 6656, 1568, 4096, 1, 1, 7>;
#endif
